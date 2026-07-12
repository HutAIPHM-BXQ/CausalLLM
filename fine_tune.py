import argparse
import importlib
import math
import os
import random
from dataclasses import asdict, dataclass
from types import SimpleNamespace
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from utils.config import load_config_yaml
from utils.dataloader import ReadCWRU, ReadHUST, ReadIMS, ReadJNU, ReadPU
from transformers import AutoTokenizer, AutoModelForCausalLM


@dataclass
class HyperParameters:

    qwen_model: str = "Qwen/Qwen3-8B"
    trust_remote_code: bool = True
    max_text_length: int = 64
    text_template: str = (
        """
        You are an experienced mechanical fault diagnosis expert in mechanical engineering. Based on the vibration signals, report the current health status of the bearing, and provide corresponding solutions and maintenance strategies if the bearing fault or damage occurs. The bearing health status is: {name}.
        """
    )
    text_pooling: str = "eos"

    proj_hidden: int = 512
    proj_dim: Optional[int] = None
    mlp_dropout: float = 0.1

    temperature: float = 0.07
    logit_scale_max: float = 100.0

    num_epochs: int = 20
    lr: float = 1.0e-4
    weight_decay: float = 1.0e-4
    grad_clip: float = 1.0
    seed: int = 42

    use_lora_signal_encoder: bool = True
    lora_r: int = 32
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_target_modules: Tuple[str, ...] = ("linear1", "linear2", "out_proj")

    freeze_signal_encoder: bool = True
    freeze_text_encoder: bool = True

    cache_text_embeddings: bool = True

    eval_every: int = 1
    save_every: int = 1

    enable_signal_generation: bool = True
    generate_max_new_tokens: int = 512
    enable_thinking: bool = True
    think_token_id: int = 151668
    signal_prefix_len: int = 1


class LoRALinear(nn.Module):
    def __init__(self, linear: nn.Linear, r: int, alpha: int, dropout: float):
        super().__init__()
        if not isinstance(linear, nn.Linear):
            raise TypeError("LoRALinear expects nn.Linear.")
        self.linear = linear
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / max(self.r, 1)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        self.linear.weight.requires_grad = False
        if self.linear.bias is not None:
            self.linear.bias.requires_grad = False

        if self.r > 0:
            self.lora_A = nn.Linear(self.linear.in_features, self.r, bias=False)
            self.lora_B = nn.Linear(self.r, self.linear.out_features, bias=False)
            nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B.weight)
        else:
            self.lora_A = None
            self.lora_B = None

    @property
    def weight(self) -> torch.nn.Parameter:
        return self.linear.weight

    @property
    def bias(self) -> Optional[torch.nn.Parameter]:
        return self.linear.bias

    @property
    def in_features(self) -> int:
        return self.linear.in_features

    @property
    def out_features(self) -> int:
        return self.linear.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.linear(x)
        if self.r <= 0:
            return out
        return out + self.lora_B(self.lora_A(self.dropout(x))) * self.scaling


def _replace_module(root: nn.Module, name: str, new_module: nn.Module) -> None:
    parts = name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_module)


def inject_lora(
    model: nn.Module,
    target_modules: Tuple[str, ...],
    r: int,
    alpha: int,
    dropout: float,
) -> int:
    replacements = []
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if not any(t in name for t in target_modules):
            continue
        replacements.append((name, module))

    for name, module in replacements:
        _replace_module(
            model, name, LoRALinear(module, r=r, alpha=alpha, dropout=dropout)
        )

    return len(replacements)


MODEL_REGISTRY = {
    "CAUSAL_LLM": ("models.causal_llm", "CausalLLM"),
}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(device_cfg: str) -> torch.device:
    if device_cfg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_cfg)


def build_dataloaders(cfg_data, cfg_train):
    def get_reader(dataset_name: str):
        dataset_name = dataset_name.upper()
        if dataset_name == "PU":
            return ReadPU
        if dataset_name == "CWRU":
            return ReadCWRU
        if dataset_name == "HUST":
            return ReadHUST
        if dataset_name == "JNU":
            return ReadJNU
        if dataset_name == "IMS":
            return ReadIMS
        raise NotImplementedError(f"Unsupported dataset: {dataset_name}")

    def load_domain(entry: dict):
        reader_cls = get_reader(entry["dataset"])
        reader_cfg = SimpleNamespace(
            path=entry.get("path"),
            batch_size=cfg_data.batch_size,
            data_length=entry.get("data_length"),
            sampling_frequency=entry.get("sampling_frequency"),
            max_samples_per_class=cfg_data.max_samples_per_class,
            modalities=entry.get("modalities"),
            category_list=entry.get("category_list"),
            num_modalities=entry.get("num_modalities"),
            sample_num_each_signal=entry.get("sample_num_each_signal"),
            window_step=entry.get("window_step"),
            train=entry.get("working_conditions"),
            test=entry.get("working_conditions"),
        )
        reader = reader_cls(reader_cfg)
        return reader.load_data()

    def collect_union_categories(domains):
        cats = []
        for d in domains:
            for c in d.get("categories", []):
                if c not in cats:
                    cats.append(c)
        return cats

    def remap_labels(label_tensor: torch.Tensor, local_cats: list, global_map: dict):
        map_tensor = torch.tensor(
            [global_map[c] for c in local_cats],
            dtype=torch.long,
            device=label_tensor.device,
        )
        return map_tensor[label_tensor]

    train_domains_cfg = cfg_data.train["data"]
    test_domains_cfg = cfg_data.test["data"]

    train_domains = [load_domain(entry) for entry in train_domains_cfg]
    test_domains = [load_domain(entry) for entry in test_domains_cfg]

    global_cats = collect_union_categories(train_domains + test_domains)
    cat2idx = {c: i for i, c in enumerate(global_cats)}

    def merge_split(domains, split_key):
        data_list = []
        label_list = []
        for dom in domains:
            x = dom[split_key]["data"]
            y = dom[split_key]["label"]
            mapped = remap_labels(y, dom.get("categories", []), cat2idx)
            data_list.append(x)
            label_list.append(mapped)
        return torch.cat(data_list, dim=0), torch.cat(label_list, dim=0)

    train_x, train_y = merge_split(train_domains, "train")
    test_x, test_y = merge_split(test_domains, "test")

    num_train = train_x.size(0)
    num_val = int(num_train * 0.2)
    num_train_actual = num_train - num_val

    g = torch.Generator()
    g.manual_seed(0)
    indices = torch.randperm(num_train, generator=g)
    train_indices = indices[:num_train_actual]
    val_indices = indices[num_train_actual:]

    train_x_actual = train_x[train_indices]
    train_y_actual = train_y[train_indices]
    val_x = train_x[val_indices]
    val_y = train_y[val_indices]

    train_ds = TensorDataset(train_x_actual, train_y_actual)
    val_ds = TensorDataset(val_x, val_y)
    test_ds = TensorDataset(test_x, test_y)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg_data.batch_size,
        shuffle=True,
        num_workers=cfg_train.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg_data.batch_size,
        shuffle=False,
        num_workers=cfg_train.num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg_data.batch_size,
        shuffle=False,
        num_workers=cfg_train.num_workers,
        pin_memory=True,
    )

    num_classes = int(torch.unique(train_y).numel())
    in_channels = train_x.shape[1]
    return train_loader, val_loader, test_loader, global_cats, in_channels, num_classes


def build_causal_model(
    cfg_model, in_channels: int, num_classes: int, device: torch.device
):
    if cfg_model.name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model name: {cfg_model.name}")
    module_path, cls_name = MODEL_REGISTRY[cfg_model.name]
    module = importlib.import_module(module_path)
    model_cls = getattr(module, cls_name)
    kwargs = dict(cfg_model.kwargs)
    kwargs["in_channels"] = in_channels
    kwargs["num_classes"] = num_classes
    model = model_cls(**kwargs).to(device)
    return model


def freeze_module(module: nn.Module) -> None:
    for p in module.parameters():
        p.requires_grad = False


def build_text_prompts(class_names: List[str], template: str) -> List[str]:
    prompts = []
    for name in class_names:
        prompts.append(template.format(name=name))
    return prompts


def _get_last_hidden(outputs) -> torch.Tensor:
    if hasattr(outputs, "last_hidden_state") and outputs.last_hidden_state is not None:
        return outputs.last_hidden_state
    if hasattr(outputs, "hidden_states") and outputs.hidden_states is not None:
        return outputs.hidden_states[-1]
    if isinstance(outputs, (tuple, list)) and len(outputs) > 0:
        return outputs[0]
    raise AttributeError("Model outputs do not contain hidden states.")


def pool_text(outputs, attention_mask: torch.Tensor, mode: str) -> torch.Tensor:
    hidden = _get_last_hidden(outputs)
    if mode == "mean":
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        summed = (hidden * mask).sum(dim=1)
        denom = mask.sum(dim=1).clamp(min=1.0)
        return summed / denom

    idx = attention_mask.sum(dim=1) - 1
    idx = idx.clamp(min=0)
    return hidden[torch.arange(hidden.size(0), device=hidden.device), idx]


def encode_texts(
    text_model: nn.Module,
    tokenizer,
    texts: List[str],
    max_length: int,
    device: torch.device,
    pooling: str,
    requires_grad: bool,
) -> torch.Tensor:
    inputs = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    context = torch.enable_grad() if requires_grad else torch.no_grad()
    with context:
        try:
            outputs = text_model(**inputs, output_hidden_states=True, return_dict=True)
        except TypeError:
            outputs = text_model(**inputs)
        pooled = pool_text(outputs, inputs["attention_mask"], mode=pooling)
    return pooled


def clip_contrastive_loss(
    signal_emb: torch.Tensor, text_emb: torch.Tensor, logit_scale: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    signal_emb = F.normalize(signal_emb, dim=-1)
    text_emb = F.normalize(text_emb, dim=-1)
    logits = logit_scale * signal_emb @ text_emb.t()
    targets = torch.arange(signal_emb.size(0), device=signal_emb.device)
    loss_i2t = F.cross_entropy(logits, targets)
    loss_t2i = F.cross_entropy(logits.t(), targets)
    return 0.5 * (loss_i2t + loss_t2i), logits


class SignalAligner(nn.Module):
    def __init__(self, signal_encoder: nn.Module, mlp: nn.Module, temperature: float):
        super().__init__()
        self.signal_encoder = signal_encoder
        self.mlp = mlp
        self.logit_scale = nn.Parameter(torch.ones([]) * math.log(1.0 / temperature))

    def encode_signal(self, x: torch.Tensor) -> torch.Tensor:
        out = self.signal_encoder(x)
        z_cls = out["z_cls"]
        proj = self.mlp(z_cls)
        return proj


class FineTuneRunner:
    def __init__(
        self,
        cfg,
        cfg_path: str,
        cfg_dict: dict,
        hparams: HyperParameters,
        run_name: str,
    ):
        self.cfg = cfg
        self.cfg_path = cfg_path
        self.cfg_dict = cfg_dict
        self.hparams = hparams
        self.run_name = run_name
        self.output_dir = os.path.join("output", run_name)

        self.device = get_device(self.cfg.train.device)
        self.train_loader = None
        self.val_loader = None
        self.test_loader = None
        self.class_names = None
        self.in_channels = None
        self.num_classes = None

        self.signal_encoder = None
        self.aligner = None
        self.text_model = None
        self.tokenizer = None
        self.class_text_emb = None

    def build_dataloaders(self):
        (
            self.train_loader,
            self.val_loader,
            self.test_loader,
            self.class_names,
            self.in_channels,
            self.num_classes,
        ) = build_dataloaders(self.cfg.data, self.cfg.train)

    def build_text_encoder(self):
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.hparams.qwen_model, trust_remote_code=self.hparams.trust_remote_code
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.text_model = AutoModelForCausalLM.from_pretrained(
            self.hparams.qwen_model,
            trust_remote_code=self.hparams.trust_remote_code,
            torch_dtype=dtype,
        )
        self.text_model.to(self.device)

        if self.hparams.freeze_text_encoder:
            freeze_module(self.text_model)
            self.text_model.eval()

    def build_signal_encoder(self):
        self.signal_encoder = build_causal_model(
            self.cfg.model, self.in_channels, self.num_classes, self.device
        )
        if getattr(self.cfg.model, "ckpt_path", None):
            ckpt_path = self.cfg.model.ckpt_path
            if ckpt_path and os.path.isfile(ckpt_path):
                state = torch.load(ckpt_path, map_location="cpu")
                self.signal_encoder.load_state_dict(state, strict=False)

        if self.hparams.freeze_signal_encoder:
            freeze_module(self.signal_encoder)

        if self.hparams.use_lora_signal_encoder:
            inject_lora(
                self.signal_encoder,
                target_modules=self.hparams.lora_target_modules,
                r=self.hparams.lora_r,
                alpha=self.hparams.lora_alpha,
                dropout=self.hparams.lora_dropout,
            )

    def build_aligner(self):
        text_hidden = getattr(self.text_model.config, "hidden_size", None)
        if text_hidden is None:
            raise ValueError("Text model hidden size not found in config.")

        proj_dim = text_hidden

        mlp = nn.Sequential(
            nn.Linear(self.signal_encoder.embed_dim, self.hparams.proj_hidden),
            nn.GELU(),
            nn.Dropout(self.hparams.mlp_dropout),
            nn.Linear(self.hparams.proj_hidden, proj_dim),
        ).to(self.device)

        self.aligner = SignalAligner(
            self.signal_encoder, mlp, self.hparams.temperature
        ).to(self.device)

    def cache_text_embeddings(self):
        if not self.hparams.cache_text_embeddings:
            return
        if not self.hparams.freeze_text_encoder:
            return
        prompts = build_text_prompts(self.class_names, self.hparams.text_template)
        emb = encode_texts(
            self.text_model,
            self.tokenizer,
            prompts,
            max_length=self.hparams.max_text_length,
            device=self.device,
            pooling=self.hparams.text_pooling,
            requires_grad=False,
        )
        self.class_text_emb = F.normalize(emb, dim=-1).detach().to(dtype=torch.float32)

    def get_text_embeddings_for_batch(self, labels: torch.Tensor) -> torch.Tensor:
        if self.class_text_emb is not None:
            return self.class_text_emb[labels]

        prompts = [
            self.hparams.text_template.format(name=self.class_names[int(i)])
            for i in labels.detach().cpu().tolist()
        ]
        emb = encode_texts(
            self.text_model,
            self.tokenizer,
            prompts,
            max_length=self.hparams.max_text_length,
            device=self.device,
            pooling=self.hparams.text_pooling,
            requires_grad=not self.hparams.freeze_text_encoder,
        )
        return emb

    @torch.no_grad()
    def eval_epoch(self, loader: DataLoader) -> Tuple[float, float]:
        self.aligner.eval()
        total_loss = 0.0
        total_samples = 0
        total_correct = 0

        if self.class_text_emb is None:
            prompts = build_text_prompts(self.class_names, self.hparams.text_template)
            emb = encode_texts(
                self.text_model,
                self.tokenizer,
                prompts,
                max_length=self.hparams.max_text_length,
                device=self.device,
                pooling=self.hparams.text_pooling,
                requires_grad=False,
            )
            class_text_emb = F.normalize(emb, dim=-1).to(dtype=torch.float32)
        else:
            class_text_emb = self.class_text_emb

        for x, y in loader:
            x = x.to(self.device)
            y = y.to(self.device)

            signal_emb = self.aligner.encode_signal(x)
            text_emb = self.get_text_embeddings_for_batch(y).to(signal_emb.dtype)
            logit_scale = self.aligner.logit_scale.exp()
            loss, _ = clip_contrastive_loss(signal_emb, text_emb, logit_scale)

            sim = (
                F.normalize(signal_emb, dim=-1)
                @ class_text_emb.to(signal_emb.dtype).t()
            )
            preds = sim.argmax(dim=1)
            correct = (preds == y).sum().item()

            batch_size = y.size(0)
            total_loss += loss.item() * batch_size
            total_correct += correct
            total_samples += batch_size

        avg_loss = total_loss / max(total_samples, 1)
        acc = total_correct / max(total_samples, 1)
        return avg_loss, acc

    def train_epoch(self, optimizer) -> Tuple[float, float]:
        self.aligner.train()
        total_loss = 0.0
        total_samples = 0
        total_correct = 0
        logit_scale_max = math.log(self.hparams.logit_scale_max)

        for step, (x, y) in enumerate(self.train_loader, start=1):
            x = x.to(self.device)
            y = y.to(self.device)

            optimizer.zero_grad()

            signal_emb = self.aligner.encode_signal(x)
            text_emb = self.get_text_embeddings_for_batch(y).to(signal_emb.dtype)
            logit_scale = self.aligner.logit_scale.exp()
            loss, _ = clip_contrastive_loss(signal_emb, text_emb, logit_scale)

            loss.backward()
            if self.hparams.grad_clip and self.hparams.grad_clip > 0:
                nn.utils.clip_grad_norm_(
                    [p for p in self.aligner.parameters() if p.requires_grad],
                    self.hparams.grad_clip,
                )
            optimizer.step()

            with torch.no_grad():
                self.aligner.logit_scale.clamp_(max=logit_scale_max)
                if self.class_text_emb is not None:
                    sim = (
                        F.normalize(signal_emb, dim=-1)
                        @ self.class_text_emb.to(signal_emb.dtype).t()
                    )
                    preds = sim.argmax(dim=1)
                    correct = (preds == y).sum().item()
                else:
                    correct = 0

            batch_size = y.size(0)
            total_loss += loss.item() * batch_size
            total_correct += correct
            total_samples += batch_size

        avg_loss = total_loss / max(total_samples, 1)
        acc = total_correct / max(total_samples, 1)
        return avg_loss, acc

    def save_checkpoint(self, epoch: int, tag: str):
        os.makedirs(self.output_dir, exist_ok=True)
        ckpt = {
            "epoch": epoch,
            "mlp": self.aligner.mlp.state_dict(),
            "logit_scale": self.aligner.logit_scale.detach().cpu(),
            "hparams": asdict(self.hparams),
            "class_names": self.class_names,
        }

        trainable_names = {
            name
            for name, p in self.aligner.signal_encoder.named_parameters()
            if p.requires_grad
        }
        if trainable_names:
            trainable = {
                k: v.detach().cpu()
                for k, v in self.aligner.signal_encoder.state_dict().items()
                if k in trainable_names
            }
            if trainable:
                ckpt["signal_trainable"] = trainable

        path = os.path.join(self.output_dir, f"{tag}.pt")
        torch.save(ckpt, path)

    def run(self):
        self.build_dataloaders()
        self.build_text_encoder()
        self.build_signal_encoder()
        self.build_aligner()

        if self.hparams.cache_text_embeddings and self.hparams.freeze_text_encoder:
            self.cache_text_embeddings()

        trainable_params = [p for p in self.aligner.parameters() if p.requires_grad]

        optimizer = torch.optim.AdamW(
            trainable_params, lr=self.hparams.lr, weight_decay=self.hparams.weight_decay
        )

        best_acc = 0.0
        best_path = os.path.join(self.output_dir, "best.pt")

        for epoch in range(1, self.hparams.num_epochs + 1):
            train_loss, train_acc = self.train_epoch(optimizer)

            if epoch % self.hparams.eval_every == 0:
                val_loss, val_acc = self.eval_epoch(self.val_loader)
                if val_acc > best_acc:
                    best_acc = val_acc
                    self.save_checkpoint(epoch, "best")

            if epoch % self.hparams.save_every == 0:
                self.save_checkpoint(epoch, f"epoch_{epoch:03d}")

        if os.path.isfile(best_path):
            ckpt = torch.load(best_path, map_location="cpu")
            self.aligner.mlp.load_state_dict(ckpt["mlp"], strict=True)
            self.aligner.logit_scale.data = ckpt["logit_scale"].to(self.device)
        test_loss, test_acc = self.eval_epoch(self.test_loader)

        if self.hparams.enable_signal_generation:
            try:
                sample_x, sample_y = next(iter(self.test_loader))
                sample_x = sample_x.to(self.device)
                sample_y = sample_y.to(self.device)
                signal_emb = self.aligner.encode_signal(sample_x[:1])
                self.generate_llm_reply_from_signal(signal_emb)
            except Exception:
                pass

    @torch.no_grad()
    def generate_llm_reply_from_signal(
        self, signal_emb: torch.Tensor
    ) -> Tuple[str, str]:
        prefix_len = max(1, int(self.hparams.signal_prefix_len))
        emb_dtype = self.text_model.get_input_embeddings().weight.dtype
        prefix_embeds = signal_emb.to(emb_dtype).unsqueeze(1)
        if prefix_len > 1:
            prefix_embeds = prefix_embeds.repeat(1, prefix_len, 1)

        inputs_embeds = prefix_embeds
        attention_mask = torch.ones(
            (inputs_embeds.size(0), inputs_embeds.size(1)),
            device=inputs_embeds.device,
            dtype=torch.long,
        )

        pad_token_id = self.tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = self.tokenizer.eos_token_id

        generated_ids = self.text_model.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            max_new_tokens=self.hparams.generate_max_new_tokens,
            pad_token_id=pad_token_id,
        )
        output_ids = generated_ids[0][inputs_embeds.size(1) :].tolist()

        try:
            index = len(output_ids) - output_ids[::-1].index(
                self.hparams.think_token_id
            )
        except ValueError:
            index = 0

        thinking_content = self.tokenizer.decode(
            output_ids[:index], skip_special_tokens=True
        ).strip("\n")
        content = self.tokenizer.decode(
            output_ids[index:], skip_special_tokens=True
        ).strip("\n")
        return thinking_content, content


def parse_args():
    parser = argparse.ArgumentParser(
        description="CLIP-style fine-tune for CausalLLM + Qwen"
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Config YAML for CausalLLM data/model",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="fine_tune",
        help="Output directory name under output/",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Override config values, e.g. train.lr=1e-4 (can be used multiple times)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    cfg, cfg_path, cfg_dict = load_config_yaml(args.config, args.override)

    hparams = HyperParameters()
    set_seed(hparams.seed)
    runner = FineTuneRunner(cfg, cfg_path, cfg_dict, hparams, args.name)
    runner.run()


if __name__ == "__main__":
    main()
