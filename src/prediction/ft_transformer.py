"""FT-Transformer for the clinical12 schema; train-only helpers, no split or holdout access.

Mirrors the portable inference interface of ``candidates.CandidateModel``: ``predict_proba``
accepts any frame/profile containing CLINICAL12 (extra columns are ignored, NaN is allowed).
"""
from copy import deepcopy
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from sklearn.utils.class_weight import compute_sample_weight
from torch import nn

from src.data.profile import CLINICAL12, FEATURE_SCHEMA
from src.prediction.training import validate_training_frame

NUMERIC = ("_AGE80", "BMI", "MENTHLTH")
CATEGORICAL = tuple(name for name in CLINICAL12 if name not in NUMERIC)
DEFAULT_CONFIG = {
    "id": "ft_d64_l3", "family": "ft_transformer", "d": 64, "blocks": 3, "heads": 4,
    "ffn": 128, "dropout": .1, "lr": 3e-4, "epochs": 15, "batch": 2048,
    "weight_decay": 1e-5, "warmup_epochs": 1, "clip": 1.,
}


class FTPreprocessor:
    """Learn clipping/scaling on fit rows only. Category index 0 means missing or unseen."""

    def fit(self, frame):
        data = frame[list(CLINICAL12)].astype(float)
        self.codes = {name: np.array(sorted(FEATURE_SCHEMA[name]["choices"]), dtype=float) for name in CATEGORICAL}
        self.bounds, self.center, self.scale = {}, {}, {}
        for name in NUMERIC:
            values = data[name].to_numpy()
            values = values[np.isfinite(values)]
            low, high = np.percentile(values, [.1, 99.9])
            clipped = np.clip(values, low, high)
            self.bounds[name] = (float(low), float(high))
            self.center[name] = float(np.mean(clipped))
            self.scale[name] = float(np.std(clipped)) or 1.
        self.median = {name: float(np.median(np.clip(data[name].dropna().to_numpy(), *self.bounds[name])))
                       for name in NUMERIC}
        return self

    @property
    def cardinalities(self):
        return [len(self.codes[name]) + 1 for name in CATEGORICAL]

    def transform(self, frame):
        data = frame[list(CLINICAL12)].astype(float)
        categories = np.zeros((len(data), len(CATEGORICAL)), dtype=np.int64)
        for column, name in enumerate(CATEGORICAL):
            values, codes = data[name].to_numpy(), self.codes[name]
            valid = np.isfinite(values)
            position = np.searchsorted(codes, np.where(valid, values, codes[0]))
            position = np.clip(position, 0, len(codes) - 1)
            matched = valid & (codes[position] == values)
            categories[:, column] = np.where(matched, position + 1, 0)
        numbers = np.zeros((len(data), len(NUMERIC)), dtype=np.float32)
        missing = np.zeros_like(numbers)
        for column, name in enumerate(NUMERIC):
            values = data[name].to_numpy()
            unknown = ~np.isfinite(values)
            filled = np.where(unknown, self.median[name], np.clip(values, *self.bounds[name]))
            numbers[:, column] = (filled - self.center[name]) / self.scale[name]
            missing[:, column] = unknown
        return (torch.from_numpy(categories), torch.from_numpy(numbers), torch.from_numpy(missing))


class FTNet(nn.Module):
    def __init__(self, cardinalities, n_numeric, d=64, blocks=3, heads=4, ffn=128, dropout=.1):
        super().__init__()
        self.categories = nn.ModuleList(nn.Embedding(count, d) for count in cardinalities)
        scale = 1 / np.sqrt(d)
        self.weight = nn.Parameter(torch.empty(n_numeric, d).uniform_(-scale, scale))
        self.bias = nn.Parameter(torch.empty(n_numeric, d).uniform_(-scale, scale))
        self.missing = nn.Parameter(torch.empty(n_numeric, d).uniform_(-scale, scale))
        self.cls = nn.Parameter(torch.empty(1, 1, d).uniform_(-scale, scale))
        for embedding in self.categories:
            nn.init.uniform_(embedding.weight, -scale, scale)
        layer = nn.TransformerEncoderLayer(d, heads, ffn, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, blocks, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.ReLU(), nn.Linear(d, 1))

    def forward(self, categories, numbers, missing):
        tokens = torch.stack([embedding(categories[:, i]) for i, embedding in enumerate(self.categories)], 1)
        numeric = numbers.unsqueeze(-1) * self.weight + self.bias + missing.unsqueeze(-1) * self.missing
        sequence = torch.cat([self.cls.expand(len(numbers), -1, -1), tokens, numeric], 1)
        return self.head(self.encoder(sequence)[:, 0]).squeeze(-1)


def build_network(config, preprocessor):
    return FTNet(preprocessor.cardinalities, len(NUMERIC), config["d"], config["blocks"],
                 config["heads"], config["ffn"], config["dropout"])


class FTModel:
    """Portable inference interface accepted by the artifact tooling (predict_proba/columns)."""
    def __init__(self, config, network, preprocessor, history=None):
        self.config = deepcopy(config)
        self.columns = CLINICAL12
        self.model = network
        self.preprocessor = preprocessor
        self.training_history = history or []

    @classmethod
    def from_state(cls, config, preprocessor, state_dict, history=None):
        network = build_network(config, preprocessor)
        network.load_state_dict(state_dict)
        return cls(config, network, preprocessor, history)

    def predict_proba(self, frame):
        inputs = self.preprocessor.transform(frame[list(self.columns)])
        self.model.eval()
        with torch.inference_mode():
            scores = np.concatenate([
                torch.sigmoid(self.model(*(part[start:start + 8192] for part in inputs))).numpy().astype(np.float64)
                for start in range(0, len(inputs[0]), 8192)])
        return np.column_stack([1 - scores, scores])


def sample_weights(frame):
    labels = frame.target.to_numpy(dtype=np.int64)
    return compute_sample_weight("balanced", labels) * np.where(frame._AGE80.le(44) & frame.target.eq(1), 1.5, 1.)


def optimizer_groups(network, weight_decay):
    decay, plain = [], []
    for name, parameter in network.named_parameters():
        skip = parameter.ndim < 2 or name.startswith("categories.") or name in {"weight", "bias", "missing", "cls"}
        (plain if skip else decay).append(parameter)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": plain, "weight_decay": 0.}]


def fit_ft(frame, config=None, seed=2025, threads=None, epoch_callback=None):
    config = {**DEFAULT_CONFIG, **(config or {})}
    if config["family"] != "ft_transformer" or config["d"] % config["heads"]:
        raise ValueError("invalid FT-Transformer configuration")
    if not isinstance(config["epochs"], int) or config["epochs"] < 1:
        raise ValueError("epochs must be a positive integer")
    validate_training_frame(frame)
    previous = torch.are_deterministic_algorithms_enabled()
    if threads:
        torch.set_num_threads(threads)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    try:
        preprocessor = FTPreprocessor().fit(frame)
        categories, numbers, missing = preprocessor.transform(frame)
        targets = torch.from_numpy(frame.target.to_numpy(dtype=np.float32))
        weights = torch.from_numpy(sample_weights(frame).astype(np.float32))
        network = build_network(config, preprocessor)
        optimizer = torch.optim.AdamW(optimizer_groups(network, config["weight_decay"]), lr=config["lr"])
        batch, rows = config["batch"], len(targets)
        steps = -(-rows // batch)
        total, warmup = steps * config["epochs"], steps * config["warmup_epochs"]
        schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: (step + 1) / warmup if step < warmup
            else .01 + .99 * .5 * (1 + np.cos(np.pi * (step - warmup) / max(1, total - warmup))))
        rng = np.random.default_rng(seed)
        criterion = nn.BCEWithLogitsLoss(reduction="none")
        history = []
        for epoch in range(config["epochs"]):
            tick, running = perf_counter(), 0.
            network.train()
            order = rng.permutation(rows)
            for start in range(0, rows, batch):
                index = torch.from_numpy(order[start:start + batch])
                optimizer.zero_grad(set_to_none=True)
                logits = network(categories[index], numbers[index], missing[index])
                loss = (criterion(logits, targets[index]) * weights[index]).mean()
                if not torch.isfinite(loss):
                    raise RuntimeError("nonfinite FT-Transformer loss")
                loss.backward()
                nn.utils.clip_grad_norm_(network.parameters(), config["clip"])
                optimizer.step()
                schedule.step()
                running += float(loss.detach()) * len(index)
            history.append({"epoch": epoch + 1, "loss": running / rows, "seconds": perf_counter() - tick})
            if epoch_callback is not None:
                epoch_callback(epoch + 1, FTModel(config, network, preprocessor, history))
        network.eval()
        return FTModel(config, network, preprocessor, history)
    finally:
        torch.use_deterministic_algorithms(previous)


def fit_ft_candidate(config, frame, seed=2025):
    """Adapter with the ``fit_fn(config, frame, seed=...)`` signature used by the study classes."""
    return fit_ft(frame, config, seed=seed)
