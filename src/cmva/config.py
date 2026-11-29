"""Load the YAML config, optionally with the `tiny` overrides for a CPU smoke test."""

import copy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"


def _merge(base, override):
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path=DEFAULT_CONFIG, tiny=False):
    cfg = yaml.safe_load(Path(path).read_text())
    overrides = cfg.pop("tiny", {})
    if tiny:
        cfg = _merge(cfg, overrides)
        cfg["paths"]["outputs"] = str(Path(cfg["paths"]["outputs"]) / "tiny")
    # Relative paths are relative to the repository root, wherever the code is run from.
    cfg["paths"] = {k: str(p if Path(p).is_absolute() else ROOT / p) for k, p in cfg["paths"].items()}
    cfg.setdefault("reward", "bert")
    return cfg


def output_path(cfg, name):
    """outputs/<name>, or outputs/<name>_rag when the agents are rewarded by the RAG judge instead of BERT."""
    return Path(cfg["paths"]["outputs"]) / (f"{name}_rag" if cfg["reward"] == "rag" else name)
