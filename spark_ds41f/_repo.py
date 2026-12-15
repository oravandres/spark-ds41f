"""Locate the spark-ds41f repository checkout for both in-tree and installed entry points."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ENV_VAR = "SPARK_DS41F_ROOT"
_MARKERS = ("config/cluster.json", "scripts/recipe.py")


def is_checkout(path: Path) -> bool:
    return all((path / marker).is_file() for marker in _MARKERS)


def resolve_repo_root(package_file: str | Path | None = None) -> Path:
    """Resolve the repository checkout root.

    Lookup order:
    1. ``SPARK_DS41F_ROOT`` when explicitly set (validated immediately).
    2. Parent directory of the ``spark_ds41f`` package when run in-tree or editable.
    3. Current working directory or any of its ancestors containing a checkout.

    Raises ``SystemExit`` with an actionable message when invoked from an installed
    package outside any repository checkout.
    """
    configured = os.environ.get(ENV_VAR, "").strip()
    if configured:
        candidate = Path(configured).expanduser().resolve()
        if is_checkout(candidate):
            return candidate
        raise SystemExit(
            f"{ENV_VAR}={configured!r} is not a spark-ds41f checkout "
            f"(missing {', '.join(_MARKERS)})"
        )

    pkg_parent = Path(package_file or __file__).resolve().parents[1]
    if is_checkout(pkg_parent):
        return pkg_parent

    cwd = Path.cwd().resolve()
    for ancestor in (cwd, *cwd.parents):
        if is_checkout(ancestor):
            return ancestor

    raise SystemExit(
        "spark-ds41f control-plane commands require a repository checkout "
        "(configs, manifests, and helper scripts are not bundled in the wheel): "
        f"run from inside a checkout, set {ENV_VAR}=/path/to/spark-ds41f, "
        "or use bin/spark from the checkout."
    )


def ensure_scripts_on_path(root: Path) -> None:
    scripts = str(root / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
