import os
import csv
import re
import numpy as np
import torch
from scipy.io import loadmat


class ReadDataset:
    def __init__(self, configs):
        self.configs = configs
        self.data_length = getattr(configs, "data_length", 2048)
        self.sampling_frequency = getattr(configs, "sampling_frequency", 64000)
        self.max_samples_per_class = getattr(configs, "max_samples_per_class", 1000)
        self.category_list = getattr(configs, "category_list", None)

    @staticmethod
    def normalization_processing(x: torch.Tensor) -> torch.Tensor:

        mean = x.mean()
        std = x.std()
        std = torch.clamp(std, min=1e-6)
        return (x - mean) / std

    def load_data(self):
        def collect_categories(working_conditions):
            cats = []
            for condition in working_conditions or []:
                file_list = condition.get("file_list", {})
                for name in file_list.keys():
                    if name not in cats:
                        cats.append(name)
            return cats

        if self.category_list:
            categories = list(self.category_list)
        else:
            categories = []
            for c in collect_categories(self.train_cfg) + collect_categories(
                self.test_cfg
            ):
                if c not in categories:
                    categories.append(c)

        self.category_list = categories
        category2label = {c: i for i, c in enumerate(categories)}
        train_data, train_label = self.build_split(self.train_cfg, category2label)
        test_data, test_label = self.build_split(self.test_cfg, category2label)

        return {
            "train": {"data": train_data, "label": train_label},
            "test": {"data": test_data, "label": test_label},
            "categories": categories,
        }


class ReadPU(ReadDataset):

    def __init__(self, configs):
        super().__init__(configs)

        self.path = configs.path
        self.batch_size = configs.batch_size

        default_modalities = [
            "force",
            "phase_current_1",
            "speed",
            "torque",
            "vibration_1",
        ]
        self.modalities = getattr(configs, "modalities", default_modalities)
        self.num_modalities = getattr(configs, "num_modalities", len(self.modalities))
        self.modalities = self.modalities[: self.num_modalities]
        self.window_step = getattr(configs, "window_step", None)

        self.train_cfg = configs.train
        self.test_cfg = configs.test

    @staticmethod
    def read_file(mat_path: str) -> dict:

        base = os.path.splitext(os.path.basename(mat_path))[0]
        raw = loadmat(mat_path, struct_as_record=False, squeeze_me=True)

        if base not in raw:
            raise KeyError(f"Key '{base}' not found in mat file: {mat_path}")

        root = raw[base].Y
        signals_cell_row = [root[i].Data for i in range(len(root))]

        force = np.asarray(signals_cell_row[0]).squeeze()
        phase_current_1 = np.asarray(signals_cell_row[1]).squeeze()
        speed = np.asarray(signals_cell_row[3]).squeeze()
        torque = np.asarray(signals_cell_row[5]).squeeze()
        vibration_1 = np.asarray(signals_cell_row[6]).squeeze()

        return {
            "force": torch.as_tensor(force, dtype=torch.float32),
            "phase_current_1": torch.as_tensor(phase_current_1, dtype=torch.float32),
            "speed": torch.as_tensor(speed, dtype=torch.float32),
            "torque": torch.as_tensor(torque, dtype=torch.float32),
            "vibration_1": torch.as_tensor(vibration_1, dtype=torch.float32),
        }

    def build_split(self, split_cfg, category2label: dict):

        segments = []
        labels = []
        working_conditions = split_cfg

        for condition in working_conditions:
            wc = condition["working_condition"]
            rpm = condition["rotating_speed"]
            file_list = condition["file_list"]

            for this_ctgr in self.category_list:
                label = category2label[this_ctgr]

                if this_ctgr not in file_list:
                    raise KeyError(f"file_list missing category: {this_ctgr}")
                ctgr_files = file_list[this_ctgr]

                for file_suffix in ctgr_files:
                    key_name = f"{wc}_{file_suffix}"
                    mat_path = os.path.join(self.path, key_name + ".mat")

                    modal_dict = self.read_file(mat_path)

                    selected_signals = [modal_dict[name] for name in self.modalities]
                    lengths = [sig.shape[0] for sig in selected_signals]
                    min_len = min(lengths)
                    selected_signals = [sig[:min_len] for sig in selected_signals]
                    data_per_file = torch.stack(selected_signals, dim=1)

                    T_total = data_per_file.shape[0]
                    L = self.data_length
                    if T_total < L:
                        print(
                            f"[WARN] {mat_path} length {T_total} < data_length {L}, skip"
                        )
                        continue

                    max_start = T_total - L
                    step = int(self.window_step)
                    if step <= 0:
                        step = L
                    starts = list(range(0, max_start + 1, step))
                    if starts and starts[-1] != max_start:
                        starts.append(max_start)

                    for k in starts:
                        seg = data_per_file[k : k + L, :]
                        seg_norm = self.normalization_processing(seg)
                        segments.append(seg_norm)
                        labels.append(label)

        label_tensor = torch.tensor(labels, dtype=torch.long)
        if label_tensor.numel() > 0:
            keep_indices = []
            for ctgr, label in category2label.items():
                idx = (label_tensor == label).nonzero(as_tuple=False).view(-1)
                if idx.numel() > self.max_samples_per_class:
                    perm = torch.randperm(idx.numel())
                    idx = idx[perm[: self.max_samples_per_class]]
                keep_indices.append(idx)
            keep_indices = torch.cat(keep_indices, dim=0)
            keep_indices = keep_indices[torch.randperm(keep_indices.numel())]
            segments = [segments[i] for i in keep_indices.tolist()]
            label_tensor = label_tensor[keep_indices]

        data_tensor = torch.stack(segments, dim=0)
        data_tensor = data_tensor.permute(0, 2, 1).contiguous()

        return data_tensor, label_tensor


class ReadCWRU(ReadDataset):

    def __init__(self, configs):
        super().__init__(configs)
        self.path = configs.path
        self.batch_size = configs.batch_size
        self.modalities = getattr(configs, "modalities", ["DE_time"])
        self.num_modalities = getattr(configs, "num_modalities", len(self.modalities))
        self.window_step = getattr(configs, "window_step", None)
        self.train_cfg = configs.train
        self.test_cfg = configs.test

    @staticmethod
    def read_file(mat_path: str, modalities: list) -> dict:
        raw = loadmat(mat_path, squeeze_me=True, struct_as_record=False)
        modal_tensors = {}
        keys = [k for k in raw.keys() if not k.startswith("__")]
        for modal in modalities:
            target = modal.lower()
            found_key = None
            for k in keys:
                if target in k.lower():
                    found_key = k
                    break
            data_np = np.asarray(raw[found_key]).squeeze()
            modal_tensors[modal] = torch.as_tensor(data_np, dtype=torch.float32)
        return modal_tensors

    def build_split(self, split_cfg, category2label: dict):
        segments = []
        labels = []
        working_conditions = split_cfg

        for condition in working_conditions:
            wc = str(condition["working_condition"])
            file_list = condition["file_list"]

            for this_ctgr in self.category_list:
                label = category2label[this_ctgr]
                ctgr_files = file_list[this_ctgr]
                for file_prefix in ctgr_files:
                    base = str(file_prefix)
                    suffix = f"_{wc}"
                    if not base.endswith(suffix):
                        base = f"{base}{suffix}"
                    mat_path = os.path.join(self.path, base + ".mat")
                    modal_dict = self.read_file(mat_path, self.modalities)

                    selected_signals = [modal_dict[name] for name in self.modalities]
                    lengths = [sig.shape[0] for sig in selected_signals]
                    min_len = min(lengths)
                    selected_signals = [sig[:min_len] for sig in selected_signals]
                    data_per_file = torch.stack(selected_signals, dim=1)

                    T_total = data_per_file.shape[0]
                    L = self.data_length

                    max_start = T_total - L
                    step = int(self.window_step)
                    if step <= 0:
                        step = L
                    starts = list(range(0, max_start + 1, step))
                    if starts and starts[-1] != max_start:
                        starts.append(max_start)

                    for k in starts:
                        seg = data_per_file[k : k + L, :]
                        seg_norm = self.normalization_processing(seg)
                        segments.append(seg_norm)
                        labels.append(label)

        label_tensor = torch.tensor(labels, dtype=torch.long)
        if label_tensor.numel() > 0:
            keep_indices = []
            for ctgr, label in category2label.items():
                idx = (label_tensor == label).nonzero(as_tuple=False).view(-1)
                if idx.numel() > self.max_samples_per_class:
                    perm = torch.randperm(idx.numel())
                    idx = idx[perm[: self.max_samples_per_class]]
                keep_indices.append(idx)
            keep_indices = torch.cat(keep_indices, dim=0)
            keep_indices = keep_indices[torch.randperm(keep_indices.numel())]
            segments = [segments[i] for i in keep_indices.tolist()]
            label_tensor = label_tensor[keep_indices]

        data_tensor = torch.stack(segments, dim=0)
        data_tensor = data_tensor.permute(0, 2, 1).contiguous()
        return data_tensor, label_tensor


class ReadHUST(ReadDataset):

    def __init__(self, configs):
        super().__init__(configs)
        self.path = configs.path
        self.batch_size = configs.batch_size
        self.modalities = getattr(configs, "modalities", ["x"])
        self.num_modalities = getattr(configs, "num_modalities", len(self.modalities))
        self.modalities = self.modalities[: self.num_modalities]
        self.window_step = getattr(configs, "window_step", None)
        self.train_cfg = configs.train
        self.test_cfg = configs.test
        self.sheet_name = 0

    @classmethod
    def read_file(cls, xls_path: str) -> dict:
        start_row_idx = max(22, 0)
        rows = []

        with open(xls_path, "r", encoding="utf-8", errors="ignore") as f:
            for i, line in enumerate(f):
                if i < start_row_idx:
                    continue
                line = line.strip()
                parts = line.split()
                row = [float(parts[c]) for c in [2, 3, 4]]
                rows.append(row)

        data = np.asarray(rows, dtype=np.float32)
        return {
            "x": torch.as_tensor(data[:, 0], dtype=torch.float32),
            "y": torch.as_tensor(data[:, 1], dtype=torch.float32),
            "z": torch.as_tensor(data[:, 2], dtype=torch.float32),
        }

    def build_split(self, split_cfg, category2label: dict):
        segments = []
        labels = []

        for condition in split_cfg:
            file_list = condition["file_list"]
            for this_ctgr, ctgr_files in file_list.items():
                if this_ctgr not in category2label:
                    raise KeyError(f"Unknown category: {this_ctgr}")
                label = category2label[this_ctgr]
                for file_prefix in ctgr_files:
                    base = str(file_prefix)
                    if not base.lower().endswith(".xls"):
                        base = f"{base}.xls"
                    xls_path = os.path.join(self.path, base)

                    modal_dict = self.read_file(xls_path)
                    selected_signals = [modal_dict[name] for name in self.modalities]
                    lengths = [sig.shape[0] for sig in selected_signals]
                    min_len = min(lengths)
                    selected_signals = [sig[:min_len] for sig in selected_signals]
                    data_per_file = torch.stack(selected_signals, dim=1)

                    T_total = data_per_file.shape[0]
                    L = self.data_length
                    max_start = T_total - L
                    step = int(self.window_step)
                    if step <= 0:
                        step = L
                    starts = list(range(0, max_start + 1, step))
                    if starts and starts[-1] != max_start:
                        starts.append(max_start)

                    for k in starts:
                        seg = data_per_file[k : k + L, :]
                        seg_norm = self.normalization_processing(seg)
                        segments.append(seg_norm)
                        labels.append(label)

        label_tensor = torch.tensor(labels, dtype=torch.long)
        if label_tensor.numel() > 0:
            keep_indices = []
            for ctgr, label in category2label.items():
                idx = (label_tensor == label).nonzero(as_tuple=False).view(-1)
                if idx.numel() > self.max_samples_per_class:
                    perm = torch.randperm(idx.numel())
                    idx = idx[perm[: self.max_samples_per_class]]
                keep_indices.append(idx)
            keep_indices = torch.cat(keep_indices, dim=0)
            keep_indices = keep_indices[torch.randperm(keep_indices.numel())]
            segments = [segments[i] for i in keep_indices.tolist()]
            label_tensor = label_tensor[keep_indices]

        data_tensor = torch.stack(segments, dim=0)
        data_tensor = data_tensor.permute(0, 2, 1).contiguous()
        return data_tensor, label_tensor


class ReadJNU(ReadDataset):

    _NUM_RE = re.compile(r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?")

    def __init__(self, configs):
        super().__init__(configs)
        self.path = configs.path
        self.batch_size = configs.batch_size
        self.modalities = ["vibration"]
        self.num_modalities = 1
        self.window_step = getattr(configs, "window_step", None)
        self.train_cfg = configs.train
        self.test_cfg = configs.test
        self.sampling_frequency = 50000

    @classmethod
    def read_file(cls, csv_path: str) -> torch.Tensor:
        rows = []
        with open(csv_path, "r", encoding="utf-8", errors="ignore", newline="") as f:
            reader = csv.reader(f)
            for row in reader:
                rows.append(row)
        first_row = rows[0]
        data = []

        if first_row:
            cell_nums = [float(x) for x in cls._NUM_RE.findall(row[0])]
            if len(cell_nums) > 1:
                data = cell_nums
            else:
                row_nums = []
                for cell in first_row:
                    row_nums.extend([float(x) for x in cls._NUM_RE.findall(cell)])
                if len(row_nums) > 1:
                    data = row_nums

        if not data:
            col_nums = []
            for row in rows:
                if not row:
                    continue
                nums = [float(x) for x in cls._NUM_RE.findall(row[0])]
                if nums:
                    col_nums.extend(nums)
            data = col_nums
        return torch.as_tensor(np.asarray(data), dtype=torch.float32)

    def build_split(self, split_cfg, category2label: dict):
        segments = []
        labels = []

        for condition in split_cfg:
            file_list = condition["file_list"]
            for this_ctgr, ctgr_files in file_list.items():
                if this_ctgr not in category2label:
                    raise KeyError(f"Unknown category: {this_ctgr}")
                label = category2label[this_ctgr]
                for file_prefix in ctgr_files:
                    base = str(file_prefix)
                    if not base.lower().endswith(".csv"):
                        base = f"{base}.csv"
                    csv_path = os.path.join(self.path, base)

                    signal = self.read_file(csv_path)
                    data_per_file = signal.unsqueeze(1)

                    T_total = data_per_file.shape[0]
                    L = self.data_length
                    if T_total < L:
                        print(
                            f"[WARN] {csv_path} length {T_total} < data_length {L}, skip"
                        )
                        continue

                    max_start = T_total - L
                    step = int(self.window_step)
                    if step <= 0:
                        step = L
                    starts = list(range(0, max_start + 1, step))
                    if starts and starts[-1] != max_start:
                        starts.append(max_start)

                    for k in starts:
                        seg = data_per_file[k : k + L, :]
                        seg_norm = self.normalization_processing(seg)
                        segments.append(seg_norm)
                        labels.append(label)

        label_tensor = torch.tensor(labels, dtype=torch.long)
        if label_tensor.numel() > 0:
            keep_indices = []
            for ctgr, label in category2label.items():
                idx = (label_tensor == label).nonzero(as_tuple=False).view(-1)
                if idx.numel() > self.max_samples_per_class:
                    perm = torch.randperm(idx.numel())
                    idx = idx[perm[: self.max_samples_per_class]]
                keep_indices.append(idx)
            keep_indices = torch.cat(keep_indices, dim=0)
            keep_indices = keep_indices[torch.randperm(keep_indices.numel())]
            segments = [segments[i] for i in keep_indices.tolist()]
            label_tensor = label_tensor[keep_indices]

        data_tensor = torch.stack(segments, dim=0)
        data_tensor = data_tensor.permute(0, 2, 1).contiguous()
        return data_tensor, label_tensor


class ReadIMS(ReadDataset):

    _NUM_RE = re.compile(r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?")

    def __init__(self, configs):
        super().__init__(configs)
        self.path = configs.path
        self.batch_size = configs.batch_size
        self.modalities = ["vibration"]
        self.num_modalities = 1
        self.window_step = getattr(configs, "window_step", None)
        self.train_cfg = configs.train
        self.test_cfg = configs.test

    @classmethod
    def read_file(cls, csv_path: str) -> torch.Tensor:
        values = []
        with open(csv_path, "r", encoding="utf-8", errors="ignore", newline="") as f:
            reader = csv.reader(f)
            for row in reader:
                if not row:
                    continue
                nums = [float(x) for x in cls._NUM_RE.findall(row[0])]
                if nums:
                    values.extend(nums)
        return torch.as_tensor(np.asarray(values), dtype=torch.float32)

    @staticmethod
    def select_degraded_segment(signal: torch.Tensor, category: str) -> torch.Tensor:
        total = int(signal.numel())
        if total <= 0:
            return signal
        seg_len = max(1, int(total * 0.2))
        name = str(category).lower()
        if name in ("normal", "health", "healthy") or name.startswith(
            ("normal_", "health_", "healthy_")
        ):
            return signal[:seg_len]
        if (
            name == "outer"
            or name.startswith("outer_")
            or name == "inner"
            or name.startswith("inner_")
        ):
            return signal[-seg_len:]
        return signal

    def build_split(self, split_cfg, category2label: dict):
        segments = []
        labels = []

        for condition in split_cfg:
            file_list = condition["file_list"]
            for this_ctgr, ctgr_files in file_list.items():
                if this_ctgr not in category2label:
                    raise KeyError(f"Unknown category: {this_ctgr}")
                label = category2label[this_ctgr]
                for file_prefix in ctgr_files:
                    base = str(file_prefix)
                    if not base.lower().endswith(".csv"):
                        base = f"{base}.csv"
                    csv_path = os.path.join(self.path, base)
                    signal = self.read_file(csv_path)
                    signal = self.select_degraded_segment(signal, this_ctgr)
                    data_per_file = signal.unsqueeze(1)

                    T_total = data_per_file.shape[0]
                    L = self.data_length
                    max_start = T_total - L
                    step = int(self.window_step)
                    if step <= 0:
                        step = L
                    starts = list(range(0, max_start + 1, step))
                    if starts and starts[-1] != max_start:
                        starts.append(max_start)

                    for k in starts:
                        seg = data_per_file[k : k + L, :]
                        seg_norm = self.normalization_processing(seg)
                        segments.append(seg_norm)
                        labels.append(label)

        label_tensor = torch.tensor(labels, dtype=torch.long)
        if label_tensor.numel() > 0:
            keep_indices = []
            for ctgr, label in category2label.items():
                idx = (label_tensor == label).nonzero(as_tuple=False).view(-1)
                if idx.numel() > self.max_samples_per_class:
                    perm = torch.randperm(idx.numel())
                    idx = idx[perm[: self.max_samples_per_class]]
                keep_indices.append(idx)
            keep_indices = torch.cat(keep_indices, dim=0)
            keep_indices = keep_indices[torch.randperm(keep_indices.numel())]
            segments = [segments[i] for i in keep_indices.tolist()]
            label_tensor = label_tensor[keep_indices]

        data_tensor = torch.stack(segments, dim=0)
        data_tensor = data_tensor.permute(0, 2, 1).contiguous()
        return data_tensor, label_tensor
