"""Layered YAML configuration with ${ENV:default} expansion."""
from __future__ import annotations

import os
import re
from pathlib import Path

import yaml

PACKAGE_DIR = Path(__file__).resolve().parent
_SOURCE_ROOT = PACKAGE_DIR.parent
_CONFIG_OVERRIDE = os.environ.get("LLMRS_HOME")
if _CONFIG_OVERRIDE:
    ROOT = Path(_CONFIG_OVERRIDE).expanduser().resolve()
elif (_SOURCE_ROOT / "configs" / "default.yaml").is_file():
    ROOT = _SOURCE_ROOT
else:
    # For an installed wheel, keep datasets, checkpoints and results in the
    # caller's working directory rather than writing into site-packages.
    ROOT = Path.cwd().resolve()

_BUNDLED_RESOURCES = PACKAGE_DIR / "_resources"
_ENV = re.compile(r"\$\{([A-Z0-9_]+)(?::([^}]*))?\}")


class Config(dict):
    """Dictionary with attribute access."""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as err:
            raise AttributeError(key) from err


def _wrap(value):
    if isinstance(value, dict):
        return Config({k: _wrap(v) for k, v in value.items()})
    if isinstance(value, list):
        return [_wrap(v) for v in value]
    if isinstance(value, str):
        return _ENV.sub(lambda m: os.environ.get(m[1], m[2] or ""), value)
    return value


def _merge(base: dict, new: dict) -> dict:
    out = dict(base)
    for key, value in new.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def _read(path: Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def load_config(dataset=None, variant=None, ablation=None, files=(), overrides=()) -> Config:
    """Merge default.yaml, the named dataset/variant/ablation files, extra files and overrides."""
    folder = ROOT / "configs"
    if not (folder / "default.yaml").is_file():
        folder = _BUNDLED_RESOURCES / "configs"
    cfg = _read(folder / "default.yaml")
    for name, sub in ((dataset, "datasets"), (variant, "variants"), (ablation, "ablations")):
        if name:
            cfg = _merge(cfg, _read(folder / sub / f"{name}.yaml"))
    for extra in files:
        cfg = _merge(cfg, _read(Path(extra)))
    for item in overrides:
        key, _, raw = item.partition("=")
        node = cfg
        *parents, leaf = key.split(".")
        for part in parents:
            node = node.setdefault(part, {})
        node[leaf] = yaml.safe_load(raw)
    return _wrap(cfg)


def resolve(cfg: Config, key: str, *parts: str) -> Path:
    """Absolute path below one of the directories listed under `paths`."""
    base = Path(cfg.paths[key]).expanduser()
    if not base.is_absolute():
        if key == "prompts" and base == Path("prompts") and not (ROOT / base).is_dir():
            base = _BUNDLED_RESOURCES / "prompts"
        else:
            base = ROOT / base
    return base.joinpath(*parts)


def run_name(cfg: Config) -> str:
    name = f"llm-rs-{cfg.variant}"
    return f"{name}+{cfg.ablation_name}" if cfg.ablation_name else name
