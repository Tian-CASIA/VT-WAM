import re
from typing import Any, Callable
from omegaconf import OmegaConf


def _register(name: str, func: Callable) -> None:
    """Idempotently register a resolver, replacing any existing one."""
    OmegaConf.register_new_resolver(name, func, replace=True)


def _fs_slug(s: Any, *, max_len: int = 120) -> str:
    """Path / wandb friendly slug: strip, lower, replace non-word chars, trim length."""
    if s is None:
        return ""
    t = str(s).strip()
    if t == "" or t.lower() in ("null", "none", "~"):
        return ""
    t = t.lower()
    t = re.sub(r"[^\w\-\.]+", "_", t, flags=re.UNICODE)
    t = re.sub(r"_+", "_", t).strip("._-")
    if max_len > 0 and len(t) > max_len:
        t = t[:max_len].rstrip("._-")
    return t


def _task_slug(choice: Any) -> str:
    """Hydra ``choices.task`` (or empty) → directory / wandb segment; default ``train``."""
    out = _fs_slug(choice, max_len=120)
    return out if out else "train"


def _model_slug(choice: Any) -> str:
    """Hydra ``choices.model`` (or empty) → method segment; default ``vtwam``."""
    out = _fs_slug(choice, max_len=48)
    return out if out else "vtwam"


def register_default_resolvers() -> None:
    """
    Register all resolvers commonly used across entrypoints.
    Safe to call multiple times.
    """
    _register("task_slug", _task_slug)
    _register("model_slug", _model_slug)
