#!/usr/bin/env python3
"""Materialize the 3-file pure-Python vLLM quality overlay for spark-ds41f-1214.

Applies #1409 (1214 protocol keys/tool namespaces), #1414 (thinking_mode), and
#1421 (bounded silent DSML parser buffer) onto the 3 base files extracted from
either an existing vLLM source tree (--source-dir) or a local Docker image
(--image, default spark-ds41f:1214), producing a directory ready to bind-mount
read-only into /opt/spark-ds41f/candidate/vllm/vllm/ with zero image rebuild.
"""
from __future__ import annotations

import argparse
import py_compile
import shutil
import subprocess
import tempfile
from pathlib import Path

OVERLAY_FILES = (
    "vllm/tokenizers/deepseek_v41.py",
    "vllm/tokenizers/deepseek_v41_encoding.py",
    "vllm/parser/deepseek_v41.py",
)
CONTAINER_VLLM_ROOT = "/opt/spark-ds41f/candidate/vllm"
HERE = Path(__file__).resolve().parent


def read_series(series_file: Path) -> list[Path]:
    patches: list[Path] = []
    for raw in series_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        patches.append(series_file.parent / line)
    return patches


def extract_from_source(source_dir: Path, stage_dir: Path) -> None:
    for rel in OVERLAY_FILES:
        src = source_dir / rel
        if not src.is_file():
            raise SystemExit(f"Missing base file in --source-dir: {src}")
        dst = stage_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def extract_from_image(image: str, stage_dir: Path) -> None:
    cid = subprocess.check_output(["docker", "create", image], text=True).strip()
    try:
        for rel in OVERLAY_FILES:
            dst = stage_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            subprocess.check_call(
                ["docker", "cp", f"{cid}:{CONTAINER_VLLM_ROOT}/{rel}", str(dst)]
            )
    finally:
        subprocess.run(["docker", "rm", "-f", cid], check=False, stdout=subprocess.DEVNULL)


def build_overlay(
    *,
    out_dir: Path,
    source_dir: Path | None = None,
    image: str | None = None,
    series_file: Path | None = None,
) -> list[Path]:
    patches = read_series(series_file or (HERE / "series"))
    if not patches:
        raise SystemExit("No patches listed in series")
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        if source_dir is not None:
            extract_from_source(source_dir, stage)
        elif image is not None:
            extract_from_image(image, stage)
        else:
            raise SystemExit("Pass either --source-dir or --image")

        for patch in patches:
            subprocess.check_call(
                ["git", "apply", "--include=vllm/*", str(patch)],
                cwd=str(stage),
            )

        out_dir.mkdir(parents=True, exist_ok=True)
        written: list[Path] = []
        for rel in OVERLAY_FILES:
            src = stage / rel
            py_compile.compile(str(src), doraise=True)
            dst = out_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            written.append(dst)
        return written


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--source-dir", type=Path, help="vLLM root containing vllm/...")
    group.add_argument("--image", help="Docker image to copy base files from (e.g. spark-ds41f:1214)")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for the 3 patched files")
    args = ap.parse_args()

    written = build_overlay(out_dir=args.out_dir, source_dir=args.source_dir, image=args.image)
    out_abs = args.out_dir.resolve()
    print(f"Built {len(written)} patched vLLM overlay files in {out_abs}:")
    for rel in OVERLAY_FILES:
        print(f"  -v {out_abs / rel}:{CONTAINER_VLLM_ROOT}/{rel}:ro")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
