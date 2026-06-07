"""Typed loader for the three YAML config files.

Usage:
    from src.config import load_config
    cfg = load_config()
    claude_v0_model = cfg.models["generation"]["v0_claude"]
    chain_a_spec    = cfg.chains["chain_a"]
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "configs"


@dataclass
class Config:
    models: dict[str, Any]
    chains: dict[str, Any]
    datasets: dict[str, Any]
    guardrails: dict[str, Any]


def _load_yaml(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_config() -> Config:
    return Config(
        models=_load_yaml(CONFIG_DIR / "models.yaml"),
        chains=_load_yaml(CONFIG_DIR / "chains.yaml"),
        datasets=_load_yaml(CONFIG_DIR / "datasets.yaml"),
        guardrails=_load_yaml(CONFIG_DIR / "guardrails.yaml"),
    )


def resolve_model(cfg: Config, group: str, key: str) -> str:
    """Resolve a model identifier from its group + key.

    Example: resolve_model(cfg, "paraphrase", "chain_a_round2")
             -> "gemini-2.0-flash-001"
    """
    group_map = cfg.models.get(group)
    if group_map is None:
        raise KeyError(f"Unknown model group {group!r}")
    if key not in group_map:
        raise KeyError(f"Key {key!r} not in group {group!r}")
    return group_map[key]
