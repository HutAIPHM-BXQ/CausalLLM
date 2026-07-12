import math
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalLLM(nn.Module):

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        embed_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 4,
        ff_mult: int = 4,
        dropout: float = 0.1,
        latent_dim: int = 64,
        num_iv_samples: int = 3,
        use_cls_for_iv: bool = True,
        temperature: float = 0.1,
        focal_gamma: float = 2.0,
        focal_alpha: float = 1.0,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.latent_dim = latent_dim
        self.num_iv_samples = max(1, num_iv_samples)
        self.use_cls_for_iv = use_cls_for_iv
        self.temperature = temperature
        self.focal_gamma = focal_gamma
        self.focal_alpha = focal_alpha

        self.conv_down = nn.Conv1d(
            in_channels=1,
            out_channels=embed_dim,
            kernel_size=5,
            stride=4,
            padding=2,
        )
        self.token_ln = nn.LayerNorm(embed_dim)
        self.cls_ln = nn.LayerNorm(embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.token_dropout = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * ff_mult,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.iv_encoder = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.LeakyReLU(inplace=True),
        )
        self.mu_head = nn.Linear(embed_dim, latent_dim)
        self.logvar_head = nn.Linear(embed_dim, latent_dim)

        self.decoder = nn.Sequential(
            nn.Linear(embed_dim + latent_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.proj_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.LeakyReLU(inplace=True),
            nn.Linear(embed_dim, 128),
        )

        self.cls_classifier = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.LeakyReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, num_classes),
        )

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.kaiming_uniform_(self.conv_down.weight, a=math.sqrt(5))
        if self.conv_down.bias is not None:
            nn.init.zeros_(self.conv_down.bias)

    @staticmethod
    def build_sinusoidal_pos_emb(seq_len: int, dim: int, device) -> torch.Tensor:

        position = torch.arange(seq_len, device=device).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, dim, 2, device=device) * (-math.log(10000.0) / dim)
        )
        pe = torch.zeros(seq_len, dim, device=device)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe.unsqueeze(0)

    def tokenize(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:

        B, M, L = x.shape

        x_conv = self.conv_down(x.view(B * M, 1, L))
        x_conv = x_conv.permute(0, 2, 1).contiguous()
        L_reduced = x_conv.size(1)
        x_tok = x_conv.view(B, M * L_reduced, self.embed_dim)
        x_tok = self.token_ln(x_tok)

        cls = self.cls_token.expand(B, 1, -1)
        pos = self.build_sinusoidal_pos_emb(x_tok.size(1) + 1, self.embed_dim, x.device)
        tokens = torch.cat([cls, x_tok], dim=1) + pos
        tokens = self.token_dropout(tokens)
        return tokens, x_tok

    def encode_transformer(
        self, tokens: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

        z_all = self.transformer(tokens)
        z_cls = self.cls_ln(z_all[:, 0, :])
        z_feat = z_all[:, 1:, :]
        return z_all, z_cls, z_feat

    def encode_iv(
        self, z_feat: torch.Tensor, z_cls: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        if self.use_cls_for_iv:
            iv_src = z_cls
        else:
            iv_src = z_feat.mean(dim=1)
        iv_hidden = self.iv_encoder(iv_src)
        mu = self.mu_head(iv_hidden)
        logvar = self.logvar_head(iv_hidden)
        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        return mu

    def sample_iv(self, mu: torch.Tensor, logvar: torch.Tensor) -> List[torch.Tensor]:
        samples = []
        for _ in range(self.num_iv_samples):
            samples.append(self.reparameterize(mu, logvar))
        return samples

    def decode_reconstruct(
        self,
        z_feat: torch.Tensor,
        s_samples: List[torch.Tensor],
    ) -> torch.Tensor:

        recon_list = []
        B, S, _ = z_feat.shape
        for s in s_samples:
            s_expanded = s.unsqueeze(1).expand(-1, S, -1)
            dec_in = torch.cat([z_feat, s_expanded], dim=-1)
            recon_tokens = self.decoder(dec_in)
            recon_list.append(recon_tokens)
        recon_avg = torch.stack(recon_list, dim=0).mean(dim=0)
        return recon_avg

    def supervised_contrastive_loss(
        self, reps: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:

        device = reps.device
        reps = F.normalize(reps, dim=-1)
        batch_size = reps.size(0)
        if batch_size <= 1:
            return reps.new_zeros([])

        sim_matrix = torch.matmul(reps, reps.T) / self.temperature
        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(device)

        logits_mask = 1 - torch.eye(batch_size, device=device)
        mask = mask * logits_mask

        logits_max, _ = torch.max(sim_matrix, dim=1, keepdim=True)
        logits = sim_matrix - logits_max.detach()
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True) + 1e-12)
        mean_log_prob_pos = (mask * log_prob).sum(dim=1) / (mask.sum(dim=1) + 1e-12)
        loss = -mean_log_prob_pos.mean()
        return loss

    def _resolve_alpha(self, logits: torch.Tensor, targets: torch.Tensor):
        alpha = self.focal_alpha
        if isinstance(alpha, (list, tuple)):
            alpha_t = torch.tensor(alpha, device=logits.device, dtype=logits.dtype)
            return alpha_t.gather(0, targets)
        if isinstance(alpha, torch.Tensor):
            alpha_t = alpha.to(device=logits.device, dtype=logits.dtype)
            return alpha_t.gather(0, targets)
        return float(alpha)

    def focal_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce_loss)
        alpha_factor = self._resolve_alpha(logits, targets)
        loss = (1.0 - pt) ** self.focal_gamma * ce_loss
        if isinstance(alpha_factor, torch.Tensor):
            loss = alpha_factor * loss
        else:
            loss = loss * alpha_factor
        return loss.mean()

    def forward(self, x: torch.Tensor):

        B, M, _ = x.shape
        tokens, x_tok = self.tokenize(x)
        z_all, z_cls, z_feat = self.encode_transformer(tokens)
        mu, logvar = self.encode_iv(z_feat, z_cls)
        s_samples = self.sample_iv(mu, logvar)
        recon_tokens = self.decode_reconstruct(z_feat, s_samples)

        s_mean = torch.stack(s_samples, dim=0).mean(dim=0)
        logits = self.cls_classifier(z_cls)

        return {
            "logits": logits,
            "X_tok": x_tok,
            "z_all": z_all,
            "z_feat": z_feat,
            "z_cls": z_cls,
            "mu": mu,
            "logvar": logvar,
            "s_samples": s_samples,
            "s_mean": s_mean,
            "recon_tokens": recon_tokens,
        }

    def compute_losses(
        self,
        batch_x: torch.Tensor,
        batch_y: torch.Tensor,
        lambdas: dict,
    ) -> Tuple[torch.Tensor, Dict[str, float], torch.Tensor]:

        out = self.forward(batch_x)
        logits = out["logits"]
        x_tok = out["X_tok"]
        recon_tokens = out["recon_tokens"]
        lambda_recon = lambdas.get("recon", 1.0)
        lambda_contrastive = lambdas.get("contrastive", 0.85)

        ce_loss = self.focal_loss(logits, batch_y)

        recon_loss = F.mse_loss(recon_tokens, x_tok)

        reps = self.proj_head(out["z_cls"])
        contrastive_loss = self.supervised_contrastive_loss(reps, batch_y)

        total_loss = (
            ce_loss + lambda_recon * recon_loss + lambda_contrastive * contrastive_loss
        )
        loss_dict = {
            "total": total_loss.detach().item(),
            "ce": ce_loss.detach().item(),
            "recon": recon_loss.detach().item(),
            "contrastive": contrastive_loss.detach().item(),
        }
        return total_loss, loss_dict, logits
