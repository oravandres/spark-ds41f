#!/usr/bin/env python3
"""Single-process CI validators for repository JSON files and patch-stack triggers.

usage:
  validate_ci.py json [ROOT]
  validate_ci.py patch-trigger [--root ROOT] (--git-diff BASE HEAD | PATH ...)
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JSON_ROOTS = ("config", "manifests", "experiments")
LOCK_FILES = (
    "upstreams.lock.json",
    "experiments/2026-10-03-balanced-policy/upstreams-adaptive.lock.json",
)

# Historical experiment receipts saved as newline-delimited JSON with a .json suffix.
# Each file is still validated strictly line by line; any malformed line fails.
LEGACY_JSONL_PATHS = frozenset({
    "experiments/2026-10-26-spark-ds41f-candidate/1107/receipts/tp3-triangle/gate/acceptance_sweep.json",
    "experiments/2026-10-26-spark-ds41f-candidate/1107/receipts/tp3-triangle/gate/ced_cross_shape.json",
    "experiments/2026-10-26-spark-ds41f-candidate/1107/receipts/tp3-triangle/gate/controls_digest.json",
    "experiments/2026-10-26-spark-ds41f-candidate/1107/receipts/tp3-triangle/gate/controls_digest_prompt_logprobs.json",
    "experiments/2026-10-26-spark-ds41f-candidate/1107/receipts/tp3-triangle/gate/copy_probe.json",
    "experiments/2026-10-26-spark-ds41f-candidate/1107/receipts/tp3-triangle/gate/determinism.json",
    "experiments/2026-10-26-spark-ds41f-candidate/1107/receipts/tp3-triangle/gate/determinism_concurrent.json",
    "experiments/2026-10-26-spark-ds41f-candidate/1107/receipts/tp3-triangle/gate/distinct_streams_c4.json",
    "experiments/2026-10-26-spark-ds41f-candidate/1107/receipts/tp3-triangle/gate/distinct_streams_c8.json",
    "experiments/2026-10-26-spark-ds41f-candidate/1107/receipts/tp3-triangle/gate/image_digest.json",
    "experiments/2026-10-26-spark-ds41f-candidate/1107/receipts/tp3-triangle/gate/loader_report.json",
    "experiments/2026-10-26-spark-ds41f-candidate/1107/receipts/tp3-triangle/gate/logprob_ids_check.json",
    "experiments/2026-10-26-spark-ds41f-candidate/1107/receipts/tp3-triangle/gate/long_context_960k.json",
    "experiments/2026-10-26-spark-ds41f-candidate/1107/receipts/tp3-triangle/gate/prefix_extension.json",
    "experiments/2026-10-26-spark-ds41f-candidate/1107/receipts/tp3-triangle/gate/prompt_logprobs_check.json",
    "experiments/2026-10-26-spark-ds41f-candidate/1107/receipts/tp3-triangle/gate/sampled_digest.json",
    "experiments/2026-10-26-spark-ds41f-candidate/1107/receipts/tp3-triangle/gate/sink_rejection_batch.json",
    "experiments/2026-10-26-spark-ds41f-candidate/1107/receipts/tp3-triangle/gate/sink_rejection_longctx.json",
    "experiments/2026-10-26-spark-ds41f-candidate/1107/receipts/tp3-triangle/gate/sink_rejection_probes.json",
    "experiments/2026-10-26-spark-ds41f-candidate/1107/receipts/tp3-triangle/gate/token_determinism_1100.json",
    "experiments/2026-10-26-spark-ds41f-candidate/1107/receipts/tp3-triangle/gate/token_determinism_1100_logprobs.json",
    "experiments/2026-10-26-spark-ds41f-candidate/1107/receipts/tp3-triangle/gate/token_determinism_wide.json",
    "experiments/2026-10-26-spark-ds41f-candidate/1107/receipts/tp3-triangle/gate/token_determinism_wide_logprobs.json",
    "experiments/2026-10-26-spark-ds41f-candidate/1107/receipts/tp4-ring/gate/acceptance_sweep.json",
    "experiments/2026-10-26-spark-ds41f-candidate/1107/receipts/tp4-ring/gate/ced_cross_shape.json",
    "experiments/2026-10-26-spark-ds41f-candidate/1107/receipts/tp4-ring/gate/controls_digest.json",
    "experiments/2026-10-26-spark-ds41f-candidate/1107/receipts/tp4-ring/gate/controls_digest_prompt_logprobs.json",
    "experiments/2026-10-26-spark-ds41f-candidate/1107/receipts/tp4-ring/gate/copy_probe.json",
    "experiments/2026-10-26-spark-ds41f-candidate/1107/receipts/tp4-ring/gate/determinism.json",
    "experiments/2026-10-26-spark-ds41f-candidate/1107/receipts/tp4-ring/gate/determinism_concurrent.json",
    "experiments/2026-10-26-spark-ds41f-candidate/1107/receipts/tp4-ring/gate/distinct_streams_c4.json",
    "experiments/2026-10-26-spark-ds41f-candidate/1107/receipts/tp4-ring/gate/distinct_streams_c8.json",
    "experiments/2026-10-26-spark-ds41f-candidate/1107/receipts/tp4-ring/gate/image_digest.json",
    "experiments/2026-10-26-spark-ds41f-candidate/1107/receipts/tp4-ring/gate/loader_report.json",
    "experiments/2026-10-26-spark-ds41f-candidate/1107/receipts/tp4-ring/gate/logprob_ids_check.json",
    "experiments/2026-10-26-spark-ds41f-candidate/1107/receipts/tp4-ring/gate/long_context_960k.json",
    "experiments/2026-10-26-spark-ds41f-candidate/1107/receipts/tp4-ring/gate/prefix_extension.json",
    "experiments/2026-10-26-spark-ds41f-candidate/1107/receipts/tp4-ring/gate/prompt_logprobs_check.json",
    "experiments/2026-10-26-spark-ds41f-candidate/1107/receipts/tp4-ring/gate/sampled_digest.json",
    "experiments/2026-10-26-spark-ds41f-candidate/1107/receipts/tp4-ring/gate/sink_rejection_batch.json",
    "experiments/2026-10-26-spark-ds41f-candidate/1107/receipts/tp4-ring/gate/sink_rejection_longctx.json",
    "experiments/2026-10-26-spark-ds41f-candidate/1107/receipts/tp4-ring/gate/sink_rejection_probes.json",
    "experiments/2026-10-26-spark-ds41f-candidate/1107/receipts/tp4-ring/gate/token_determinism_1100.json",
    "experiments/2026-10-26-spark-ds41f-candidate/1107/receipts/tp4-ring/gate/token_determinism_1100_logprobs.json",
    "experiments/2026-10-26-spark-ds41f-candidate/1107/receipts/tp4-ring/gate/token_determinism_wide.json",
    "experiments/2026-10-26-spark-ds41f-candidate/1107/receipts/tp4-ring/gate/token_determinism_wide_logprobs.json",
    "experiments/2026-10-26-spark-ds41f-candidate/candidate-72/receipts/tp4-ring/c16-distinct.json",
    "experiments/2026-10-26-spark-ds41f-candidate/candidate-72/receipts/tp4-ring/c4-distinct.json",
    "experiments/2026-10-26-spark-ds41f-candidate/candidate-72/receipts/tp4-ring/c8-distinct.json",
    "experiments/2026-11-17-c1-floor-now/receipts/trace/decode.json",
    "experiments/2026-11-17-dspark-turn-learning/receipts/comm-profile/comm/decode.json",
    "experiments/2026-11-17-dspark-turn-learning/receipts/comm-profile/off/decode.json",
    "experiments/2026-11-17-indexer-decode-share/receipts/tp4-switched/profile-again/decode.json",
    "experiments/2026-11-17-indexer-decode-share/receipts/tp4-switched/profile-real-rows/decode.json",
    "experiments/2026-11-17-indexer-decode-share/receipts/tp4-switched/profile/decode.json",
})

# Historical archived non-JSON files pinned by exact path and SHA-256 so they stay
# preserved unchanged while any edit or new malformed .json file fails CI.
LEGACY_NON_JSON_DIGESTS: dict[str, str] = {
    "experiments/2026-10-26-spark-ds41f-candidate/1107/receipts/tp3-triangle/evals/vision-eval/score.json":
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "experiments/2026-10-26-spark-ds41f-candidate/1107/receipts/tp3-triangle/gate/vision_check.json":
        "87049b115cee80cc8be5f463051b4ef714656e4834ba3c2417f1e8ad493b5948",
    "experiments/2026-10-26-spark-ds41f-candidate/1107/receipts/tp4-ring/gate/vision_check.json":
        "b369b484b61a661e3da53a2a7dd3cd8b19f816b330e1894f7807284b4a63e7be",
}

PATCH_TRIGGER_EXACT = frozenset({
    "upstreams.lock.json",
    "bin/spark",
    "spark_ds41f/__init__.py",
    "spark_ds41f/build.py",
    "spark_ds41f/cli.py",
    "spark_ds41f/config.py",
    ".github/workflows/validate.yml",
})
PATCH_TRIGGER_PREFIXES = (
    "patches/",
    "scripts/",
    "experiments/2026-10-03-balanced-policy/",
)
NESTED_PATCH_DIR_RE = re.compile(
    r"^experiments/.+/(vllm|nccl[^/]*|tilelang|sparknet)/"
)


def validate_json(root: Path = ROOT) -> dict:
    """Validate every .json file under config, manifests, and experiments."""
    started = time.perf_counter()
    total = 0
    jsonl_count = 0
    pinned_count = 0
    errors: list[tuple[str, str]] = []

    for sub in JSON_ROOTS:
        base = root / sub
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.json")):
            if not path.is_file():
                continue
            total += 1
            rel = path.relative_to(root).as_posix()
            raw = path.read_bytes()
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError as exc:
                errors.append((rel, f"invalid UTF-8: {exc}"))
                continue
            try:
                json.loads(text)
                continue
            except json.JSONDecodeError as exc:
                if rel in LEGACY_JSONL_PATHS:
                    lines = [ln for ln in text.splitlines() if ln.strip()]
                    if not lines:
                        errors.append((rel, "empty JSONL stream"))
                        continue
                    bad_line = None
                    for idx, ln in enumerate(lines, 1):
                        try:
                            json.loads(ln)
                        except json.JSONDecodeError as line_exc:
                            bad_line = f"line {idx}: {line_exc}"
                            break
                    if bad_line is not None:
                        errors.append((rel, f"malformed JSONL ({bad_line})"))
                    else:
                        jsonl_count += 1
                elif rel in LEGACY_NON_JSON_DIGESTS:
                    actual = hashlib.sha256(raw).hexdigest()
                    expected = LEGACY_NON_JSON_DIGESTS[rel]
                    if actual == expected:
                        pinned_count += 1
                    else:
                        errors.append((
                            rel,
                            f"pinned legacy exception changed (expected sha256 {expected}, got {actual})",
                        ))
                else:
                    errors.append((rel, f"invalid JSON: {exc}"))

    return {
        "total": total,
        "jsonl": jsonl_count,
        "pinned_non_json": pinned_count,
        "errors": errors,
        "seconds": round(time.perf_counter() - started, 3),
    }


def _collect_series_paths(series_path: Path, root: Path, watched_files: set[str],
                          watched_prefixes: set[str], seen: set[Path]) -> None:
    resolved_root = root.resolve()
    resolved = series_path.resolve()
    if resolved in seen or not resolved.is_file():
        return
    seen.add(resolved)
    try:
        rel_series = Path(os.path.relpath(resolved, resolved_root)).as_posix()
    except ValueError:
        return
    if not rel_series.startswith(".."):
        watched_files.add(rel_series)
        parent = Path(rel_series).parent.as_posix()
        if parent and parent != ".":
            watched_prefixes.add(parent + "/")
    for raw_line in resolved.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("include "):
            inc = (resolved.parent / line.split(None, 1)[1].strip()).resolve()
            _collect_series_paths(inc, root, watched_files, watched_prefixes, seen)
            continue
        if line.startswith("TODO-"):
            continue
        patch_resolved = (resolved.parent / line).resolve()
        try:
            rel_patch = Path(os.path.relpath(patch_resolved, resolved_root)).as_posix()
        except ValueError:
            continue
        if not rel_patch.startswith(".."):
            watched_files.add(rel_patch)


def lock_derived_watch_paths(root: Path = ROOT) -> tuple[set[str], set[str]]:
    """Derive active series, included series, and patch paths from lock files."""
    watched_files: set[str] = set()
    watched_prefixes: set[str] = set()
    seen: set[Path] = set()
    for lock_rel in LOCK_FILES:
        lock_path = root / lock_rel
        if not lock_path.is_file():
            continue
        watched_files.add(lock_rel)
        lock = json.loads(lock_path.read_text())
        for source in lock.get("sources", {}).values():
            if not isinstance(source, dict):
                continue
            series_rel = source.get("patch_series")
            if isinstance(series_rel, str) and series_rel:
                watched_files.add(series_rel)
                parent = Path(series_rel).parent.as_posix()
                if parent and parent != ".":
                    watched_prefixes.add(parent + "/")
                _collect_series_paths(root / series_rel, root, watched_files, watched_prefixes, seen)
    return watched_files, watched_prefixes


def matching_patch_triggers(changed_paths: list[str], root: Path = ROOT) -> list[str]:
    """Return changed paths that should trigger the patch-stacks and NCCL plan jobs."""
    lock_files, lock_prefixes = lock_derived_watch_paths(root)
    exact = PATCH_TRIGGER_EXACT | lock_files
    prefixes = tuple(sorted(set(PATCH_TRIGGER_PREFIXES) | lock_prefixes))
    matched: list[str] = []
    for raw in changed_paths:
        path = raw.strip().replace("\\", "/")
        while path.startswith("./"):
            path = path[2:]
        if not path:
            continue
        if path in exact or path.startswith(prefixes) or NESTED_PATCH_DIR_RE.match(path):
            matched.append(path)
    return matched


def _cmd_json(args: argparse.Namespace) -> int:
    result = validate_json(Path(args.root))
    print(
        f"Validated {result['total']} JSON files "
        f"({result['jsonl']} JSONL streams, {result['pinned_non_json']} pinned legacy exceptions) "
        f"in {result['seconds']:.2f} s"
    )
    for rel, reason in result["errors"]:
        print(f"ERROR {rel}: {reason}", file=sys.stderr)
    return 0 if not result["errors"] else 1


def _cmd_patch_trigger(args: argparse.Namespace) -> int:
    root = Path(args.root)
    if args.git_diff:
        base, head = args.git_diff
        proc = subprocess.run(
            ["git", "-C", str(root), "diff", "--name-only", base, head],
            check=True,
            capture_output=True,
            text=True,
        )
        changed = proc.stdout.splitlines()
    else:
        changed = list(args.paths)
    matched = matching_patch_triggers(changed, root=root)
    for path in matched:
        print(path)
    return 0 if matched else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="validate_ci.py")
    sub = parser.add_subparsers(dest="command", required=True)

    p_json = sub.add_parser("json", help="Validate repository JSON files in one process.")
    p_json.add_argument("root", nargs="?", default=str(ROOT))
    p_json.set_defaults(func=_cmd_json)

    p_trig = sub.add_parser("patch-trigger", help="Exit 0 if changed paths affect patch stacks.")
    p_trig.add_argument("--root", default=str(ROOT))
    p_trig.add_argument("--git-diff", nargs=2, metavar=("BASE", "HEAD"))
    p_trig.add_argument("paths", nargs="*")
    p_trig.set_defaults(func=_cmd_patch_trigger)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
