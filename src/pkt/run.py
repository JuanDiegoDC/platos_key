"""Run bookkeeping: results/<run_id>/ with config.yaml, meta.json (git commit, package versions, seed, timing)."""
from __future__ import annotations

import json
import os
import platform
import random
import subprocess
import sys
import time
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError, version

import numpy as np
import torch
import yaml

PACKAGES = ("torch", "transformers", "tokenizers", "numpy", "pandas", "pyarrow", "safetensors", "accelerate", "scipy")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def git_commit() -> dict:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], text=True, stderr=subprocess.DEVNULL).strip())
        return {"commit": commit, "dirty": dirty}
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {"commit": None, "dirty": None}


def package_versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for p in PACKAGES:
        try:
            out[p] = version(p)
        except PackageNotFoundError:
            out[p] = None
    return out


def device_info() -> dict:
    info: dict = {"cuda": torch.cuda.is_available(), "mps": torch.backends.mps.is_available()}
    if torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["gpu_mem_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
    return info


@dataclass
class Run:
    out_dir: str
    config: dict
    seed: int
    t_start: float = field(default_factory=time.time)

    def path(self, *parts: str) -> str:
        return os.path.join(self.out_dir, *parts)

    def write_json(self, name: str, obj) -> None:
        with open(self.path(name), "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, ensure_ascii=False)

    def update_meta(self, key: str, value) -> None:
        meta_path = self.path("meta.json")
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        meta[key] = value
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    def record_runtime(self, model, tokenizer, batch_size: int) -> dict:
        """Record batch size, dtype, attention implementation, padding side, device and GPU model in meta.json."""
        device = next(model.parameters()).device
        info = {
            "batch_size": int(batch_size),
            "dtype": str(model.dtype),
            "attn_implementation": getattr(model.config, "_attn_implementation", None),
            "padding_side": tokenizer.padding_side,
            "pad_token": tokenizer.pad_token,
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "model_class": type(model).__name__,
            "n_layers": len(model.model.layers),
            "hidden_size": int(model.config.hidden_size),
        }
        self.update_meta("runtime", info)
        return info

    def finish(self, summary: dict | None = None) -> None:
        elapsed = time.time() - self.t_start
        meta_path = self.path("meta.json")
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        meta["elapsed_seconds"] = round(elapsed, 1)
        meta["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        if summary is not None:
            self.write_json("summary.json", summary)


def start_run(out_dir: str, config: dict, seed: int, force: bool = False) -> Run:
    """Create results/<run_id>/, write config.yaml and meta.json, and seed python/numpy/torch."""
    if os.path.exists(out_dir) and os.listdir(out_dir):
        if not force:
            raise FileExistsError(f"{out_dir} already exists and is not empty; pass --force to overwrite")
    os.makedirs(out_dir, exist_ok=True)
    set_seed(seed)
    with open(os.path.join(out_dir, "config.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False, allow_unicode=True)
    meta = {
        "git": git_commit(),
        "packages": package_versions(),
        "python": sys.version,
        "platform": platform.platform(),
        "device": device_info(),
        "seed": seed,
        "argv": sys.argv,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return Run(out_dir=out_dir, config=config, seed=seed)


# -------------------------------------------------------------------------------------------------
# Config helpers shared by the numbered scripts
# -------------------------------------------------------------------------------------------------


def load_yaml(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        out = yaml.safe_load(f)
    if not isinstance(out, dict):
        raise ValueError(f"{path}: expected a mapping at top level")
    return out


def resolve_model(models_yaml: str, short: str) -> dict:
    """Find a model entry by its short name across all milestone lists in configs/models.yaml."""
    cfg = load_yaml(models_yaml)
    entries = [m for group in cfg.values() for m in group]
    matches = [m for m in entries if m["short"] == short]
    if len(matches) != 1:
        known = sorted(m["short"] for m in entries)
        raise KeyError(f"model short name {short!r} not found (or not unique) in {models_yaml}; known: {known}")
    return matches[0]
