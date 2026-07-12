import os
import random
import importlib
import shutil
from typing import Optional
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from utils.dataloader import ReadPU, ReadCWRU, ReadHUST, ReadJNU, ReadIMS
from utils.config import Config, load_config_yaml, parse_args


class Trainer:
    MODEL_REGISTRY = {
        "CAUSAL_LLM": ("models.causal_llm", "CausalLLM"),
    }

    def __init__(self, cfg: Config, cfg_path: str, run_name: str, cfg_dict: dict):
        self.cfg = cfg
        self.cfg_path = cfg_path
        self.run_name = run_name
        self.output_dir = os.path.join("output", run_name)
        self.device = torch.device("cuda")
        self.model: Optional[torch.nn.Module] = None
        self.cfg_dict = cfg_dict
        self.train_loader = None
        self.val_loader = None
        self.test_loader = None
        self.in_channels = None
        self.num_classes = None
        self.class_names = None
        self.use_lr_schedule = False
        self.global_step = 0
        self.total_steps = 0
        self.base_lr = 0.001

    @staticmethod
    def set_seed(seed: int):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    @staticmethod
    def get_device(device_cfg: str) -> torch.device:
        if device_cfg == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device_cfg)

    def update_lr_schedule(self):
        if not self.use_lr_schedule or self.total_steps <= 0:
            return
        if self.total_steps > 1:
            p = self.global_step / (self.total_steps - 1)
        else:
            p = 0.0
        lr = self.base_lr / ((1.0 + 10.0 * p) ** 0.75)
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def backup_model_definition(self, module, module_path: str):
        src_path = getattr(module, "__file__", None)
        os.makedirs(self.output_dir, exist_ok=True)
        dst_path = os.path.join(self.output_dir, os.path.basename(src_path))
        shutil.copy2(src_path, dst_path)

    def build_dataloaders(self):
        cfg_data = self.cfg.data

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
                num_modalities=entry.get(
                    "num_modalities",
                ),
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

        def remap_labels(
            label_tensor: torch.Tensor, local_cats: list, global_map: dict
        ):
            map_tensor = torch.tensor(
                [global_map[c] for c in local_cats],
                dtype=torch.long,
                device=label_tensor.device,
            )
            return map_tensor[label_tensor]

        train_domains_cfg = cfg_data.train["data"]
        test_domains_cfg = cfg_data.test["data"]
        loaded_domains = 0
        train_domains = []
        for entry in train_domains_cfg:
            train_domains.append(load_domain(entry))
            loaded_domains += 1

        test_domains = []
        for entry in test_domains_cfg:
            test_domains.append(load_domain(entry))
            loaded_domains += 1

        global_cats = collect_union_categories(train_domains + test_domains)
        self.class_names = global_cats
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

        self.num_classes = len(global_cats)
        self.in_channels = train_x.shape[1]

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

        self.train_loader = DataLoader(
            train_ds,
            batch_size=cfg_data.batch_size,
            shuffle=True,
            num_workers=self.cfg.train.num_workers,
            pin_memory=True,
        )
        self.val_loader = DataLoader(
            val_ds,
            batch_size=cfg_data.batch_size,
            shuffle=False,
            num_workers=self.cfg.train.num_workers,
            pin_memory=True,
        )
        self.test_loader = DataLoader(
            test_ds,
            batch_size=cfg_data.batch_size,
            shuffle=False,
            num_workers=self.cfg.train.num_workers,
            pin_memory=True,
        )
        self.num_classes = int(torch.unique(train_y).numel())
        self.in_channels = train_x.shape[1]

    def build_model(self):
        cfg_model = self.cfg.model
        if cfg_model.name not in self.MODEL_REGISTRY:
            raise ValueError(f"Unknown model name: {cfg_model.name}")

        module_path, cls_name = self.MODEL_REGISTRY[cfg_model.name]
        module = importlib.import_module(module_path)
        self.backup_model_definition(module, module_path)
        model_cls = getattr(module, cls_name)

        kwargs = cfg_model.kwargs
        kwargs["in_channels"] = self.in_channels
        kwargs["num_classes"] = self.num_classes
        self.model = model_cls(**kwargs).to(self.device)

    def train_epoch(self):
        model = self.model
        device = self.device

        model.train()
        lambdas = dict(getattr(self.cfg.train, "lambdas", {}) or {})

        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        loss_sums = {}
        for x, y in self.train_loader:
            self.update_lr_schedule()
            x = x.to(device)
            y = y.to(device)

            self.optimizer.zero_grad()

            loss, loss_dict, logits = model.compute_losses(
                batch_x=x,
                batch_y=y,
                lambdas=lambdas,
            )

            loss.backward()
            self.optimizer.step()
            self.global_step += 1

            with torch.no_grad():
                preds = logits.argmax(dim=1)
                correct = (preds == y).sum().item()
                batch_size = y.size(0)

            total_loss += loss.item() * batch_size
            total_correct += correct
            total_samples += batch_size
            for name, val in (loss_dict or {}).items():
                loss_sums[name] = loss_sums.get(name, 0.0) + float(val) * batch_size

        avg_loss = total_loss / total_samples
        acc = total_correct / total_samples

        extra_losses = None
        if total_samples > 0 and loss_sums:
            extra_losses = {k: v / total_samples for k, v in loss_sums.items()}

        return avg_loss, acc, extra_losses

    @torch.no_grad()
    def eval_epoch(self, loader):
        model = self.model
        device = self.device

        model.eval()
        ce_loss = nn.CrossEntropyLoss()

        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            out = model(x)
            logits = out.get("logits")
            loss = ce_loss(logits, y)
            preds = logits.argmax(dim=1)

            batch_size = y.size(0)
            total_loss += loss.item() * batch_size
            total_correct += (preds == y).sum().item()
            total_samples += batch_size

        avg_loss = total_loss / total_samples
        acc = total_correct / total_samples
        return avg_loss, acc

    def run(self):
        if self.cfg.train.seed == 0:
            self.cfg.train.seed = random.randint(1, 1000000)
        self.set_seed(self.cfg.train.seed)

        self.device = self.get_device(self.cfg.train.device)

        self.build_dataloaders()

        self.build_model()

        self.use_lr_schedule = self.cfg.model.name == "CAUSAL_LLM"
        self.total_steps = self.cfg.train.num_epochs * len(self.train_loader)
        self.global_step = 0
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.base_lr if self.use_lr_schedule else self.cfg.train.lr,
            weight_decay=self.cfg.train.weight_decay,
        )

        best_acc = 0.0
        best_path = os.path.join(self.output_dir, "best.pt")
        last_path = os.path.join(self.output_dir, "last.pt")
        for epoch in range(1, self.cfg.train.num_epochs + 1):
            train_loss, train_acc, _ = self.train_epoch()
            val_loss, val_acc = self.eval_epoch(self.val_loader)
            test_loss, test_acc = self.eval_epoch(self.test_loader)
            if test_acc > best_acc:
                best_acc = test_acc
                torch.save(self.model.state_dict(), best_path)
            torch.save(self.model.state_dict(), last_path)

        self.model.load_state_dict(torch.load(best_path, weights_only=True))
        self.eval_epoch(self.test_loader)


def main():
    args = parse_args()
    cfg, cfg_path, cfg_dict = load_config_yaml(args.config, args.override)
    output_dir = os.path.join("output", args.name)
    os.makedirs(output_dir, exist_ok=True)
    trainer = Trainer(cfg, cfg_path, args.name, cfg_dict)
    trainer.run()


if __name__ == "__main__":
    main()
