"""Configuration loading and enumeration of the experiment grid.

The grid has two levels:

* a **condition** is one (method, dataset, prior, ratio, mask family) combination;
* a **task** is one condition applied to one image index. Tasks are the unit of work
  that workers claim, so the run balances well over any number of GPUs.
"""

from __future__ import annotations

import copy
import dataclasses
from pathlib import Path
from typing import Any, Dict, Iterator, List

import yaml


@dataclasses.dataclass(frozen=True)
class Condition:
    """One cell of the experiment grid (all images share it)."""

    method: str      # "ours" or "dps"
    dataset: str     # target images, e.g. "celeba"
    prior: str       # diffusion prior, e.g. "bedroom"
    ratio: float     # observation ratio rho
    family: str      # mask family, e.g. "blob8"

    @property
    def ratio_tag(self) -> str:
        """Filesystem-safe ratio label, e.g. 0.25 -> 'r0.2500'."""
        return ratio_tag(self.ratio)

    @property
    def mismatch(self) -> bool:
        """True when the prior was trained on a different domain than the target."""
        return self.prior != self.dataset

    def key(self) -> str:
        return f"{self.method}/{self.dataset}/{self.prior}/{self.ratio_tag}/{self.family}"


@dataclasses.dataclass(frozen=True)
class Task:
    """One reconstruction: a condition applied to the image with index ``index``."""

    condition: Condition
    index: int

    def key(self) -> str:
        return f"{self.condition.key()}/{self.index:05d}"


def ratio_tag(ratio: float) -> str:
    return f"r{ratio:.4f}"


def load_config(path: str | Path, overrides: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """Read the YAML config and apply simple dotted-key overrides.

    Example: ``overrides={"n_images": 5, "ours.iters": 100}``.
    """
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    for dotted, value in (overrides or {}).items():
        node = cfg
        parts = dotted.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = value
    validate_config(cfg)
    return cfg


def validate_config(cfg: Dict[str, Any]) -> None:
    """Fail early, with a clear message, on the mistakes that would waste GPU time."""
    from .masks import parse_family  # local import avoids a cycle

    for ds in cfg["datasets"]:
        if ds not in cfg["priors"]:
            raise ValueError(f"dataset '{ds}' has no checkpoint in 'priors'")
    for r in cfg["ratios"]:
        if not 0.0 < float(r) < 1.0:
            raise ValueError(f"ratio {r} must be in (0, 1)")
    for fam in cfg["mask_families"]:
        parse_family(fam)  # raises on unknown names
    for name, m in cfg["methods"].items():
        if name not in ("ours", "dps"):
            raise ValueError(f"unknown method '{name}'")
        if m.get("prior_mode") not in ("all", "in_domain"):
            raise ValueError(f"methods.{name}.prior_mode must be 'all' or 'in_domain'")
        for p in m.get("priors_used", []):
            if p not in cfg["priors"]:
                raise ValueError(f"methods.{name}.priors_used: unknown prior '{p}'")
    used = {p for m in cfg["methods"].values() if m.get("enabled", True) for p in m.get("priors_used", [])}
    used |= set(cfg["datasets"])
    if cfg["image_size"] != 256 and any(cfg["priors"][p] != "tiny-random" for p in used if p in cfg["priors"]):
        raise ValueError("the Google DDPM priors are 256x256: keep image_size = 256")
    if cfg["ours"]["holdout_top_k"] < 1:
        raise ValueError("ours.holdout_top_k must be >= 1")


def iter_conditions(cfg: Dict[str, Any]) -> Iterator[Condition]:
    """Yield every condition in a stable order (grouped by prior to limit model reloads)."""
    for method, mcfg in cfg["methods"].items():
        if not mcfg.get("enabled", True):
            continue
        for dataset in cfg["datasets"]:
            if mcfg["prior_mode"] == "in_domain":
                priors = [dataset]
            else:
                priors = list(mcfg["priors_used"])
            for prior in priors:
                for ratio in cfg["ratios"]:
                    for family in cfg["mask_families"]:
                        yield Condition(method, dataset, prior, float(ratio), family)


def iter_tasks(cfg: Dict[str, Any]) -> Iterator[Task]:
    """Yield every task. Image index is the innermost loop."""
    for cond in iter_conditions(cfg):
        for idx in range(cfg["n_images"]):
            yield Task(cond, idx)


def list_images(cfg: Dict[str, Any], dataset: str) -> List[Path]:
    """The first ``n_images`` image files of a dataset folder, sorted by file name."""
    folder = Path(cfg["paths"]["data_root"]) / dataset
    if not folder.is_dir():
        raise FileNotFoundError(f"dataset folder not found: {folder}")
    exts = {".png", ".jpg", ".jpeg"}
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in exts)
    n = cfg["n_images"]
    if len(files) < n:
        raise ValueError(f"{folder} has {len(files)} images but n_images = {n}")
    return files[:n]


def dump_config(cfg: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(copy.deepcopy(cfg), f, sort_keys=False)
