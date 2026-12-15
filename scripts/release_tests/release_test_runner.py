#!/usr/bin/env python3
"""Run a release-test manifest inside the image and keep every test's outcome.

usage: release_test_runner.py MANIFEST.json OUT_DIR [--baseline RESULTS.jsonl]

The manifest's ``deselect`` node ids (each with its reason) are left out of their files.

Files run in chunks of CHUNK per pytest process (one interpreter start per chunk), each with
CHUNK_TIMEOUT. A chunk that times out, crashes, leaves no valid JUnit report, or exits non-zero
without a recorded failure is rerun file by file with FILE_TIMEOUT, so a hang or a crash costs
only its own file. OUT_DIR gets results.jsonl (one line per test file: counts, seconds, failures,
skips) and the JUnit reports. stdout ends with FAILED/ERROR lines and a pytest-style summary,
which the lab's exit verdict reads; the exit status is 0 only when every selected file passed
(empty and all-skipped gated files fail unless explicitly approved in the manifest).
"""
import argparse
import json
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from collections.abc import Iterable
from pathlib import Path

CHUNK, CHUNK_TIMEOUT, FILE_TIMEOUT = 10, 1800, 600
BASETEMP = "/c/pytest-tmp-release"
PKG_PREFIX = "packages/spark_ds41/"
CANDIDATE_PKG_ROOT = Path("/opt/spark-ds41f/candidate/spark_ds41")


DESELECT: list[str] = []


def root_for_group(is_pkg: bool) -> Path:
    if not is_pkg:
        return Path.cwd()
    if CANDIDATE_PKG_ROOT.is_dir():
        return CANDIDATE_PKG_ROOT
    local = Path.cwd().parent / "spark_ds41"
    if local.is_dir():
        return local
    return Path.cwd() / "packages/spark_ds41"


def to_local(path: str, is_pkg: bool) -> str:
    return path[len(PKG_PREFIX):] if is_pkg and path.startswith(PKG_PREFIX) else path


def pytest(paths, out: Path, tag: str, timeout: int, cwd: Path | None = None, prefix: str = ""
           ) -> tuple[object, Path, float, str]:
    report = out / f"{tag}.xml"
    report.unlink(missing_ok=True)
    local_paths = [p[len(prefix):] if prefix and p.startswith(prefix) else p for p in paths]
    deselect = []
    for node in DESELECT:
        file_part, sep, rest = node.partition("::")
        if sep and file_part in paths:
            local_file = file_part[len(prefix):] if prefix and file_part.startswith(prefix) else file_part
            deselect.extend(("--deselect", f"{local_file}::{rest}"))
    command = [sys.executable, "-m", "pytest", "-q", "-rfEs", "-p", "no:cacheprovider", *deselect,
               "-p", "tblib_stub", "-p", "offline_skip", "-p", "deepseek_models",
               "--continue-on-collection-errors",
               "-o", "junit_family=xunit1", "-o", "faulthandler_timeout=300",
               "--junitxml", str(report), "--basetemp", f"{BASETEMP}/{tag}", *local_paths]
    started = time.time()
    try:
        process = subprocess.run(command, timeout=timeout, cwd=cwd, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True)
        code, tail = process.returncode, process.stdout[-3000:]
    except subprocess.TimeoutExpired as expired:
        output = expired.stdout or b""
        code = "timeout"
        tail = (output.decode(errors="replace") if isinstance(output, bytes) else output)[-3000:]
    return code, report, time.time() - started, tail


def _apply_prefix(path: str, prefix: str) -> str:
    return f"{prefix}{path}" if prefix and not path.startswith(prefix) else path


def _resolve_case_path(case: ET.Element, prefix: str = "", expected: set[str] | None = None
                       ) -> tuple[str, str]:
    """Map a JUnit ``testcase`` element to its canonical test file path and optional class suffix."""
    raw_file = (case.get("file") or "").replace("\\", "/")
    while raw_file.startswith("./"):
        raw_file = raw_file[2:]
    classname = case.get("classname") or ""
    parts = [p for p in classname.split(".") if p]

    if raw_file:
        module_parts = raw_file[:-3].split("/") if raw_file.endswith(".py") else raw_file.split("/")
        class_suffix = ".".join(parts[len(module_parts):]) if parts[:len(module_parts)] == module_parts else ""
        prefixed = _apply_prefix(raw_file, prefix)
        if expected is None or prefixed in expected:
            return prefixed, class_suffix
        if raw_file in expected:
            return raw_file, class_suffix
        for exp in sorted(expected):
            local_exp = exp[len(prefix):] if prefix and exp.startswith(prefix) else exp
            if raw_file.endswith("/" + exp) or raw_file.endswith("/" + local_exp):
                return exp, class_suffix
        return prefixed, class_suffix

    if parts:
        if expected is not None:
            for end in range(len(parts), 0, -1):
                rel = "/".join(parts[:end]) + ".py"
                for cand in (_apply_prefix(rel, prefix), rel):
                    if cand in expected:
                        return cand, ".".join(parts[end:])
                for start in range(1, end):
                    sub = "/".join(parts[start:end]) + ".py"
                    for cand in (_apply_prefix(sub, prefix), sub):
                        if cand in expected:
                            return cand, ".".join(parts[end:])
        return _apply_prefix("/".join(parts) + ".py", prefix), ""

    return "", ""


def outcomes(report: Path, prefix: str = "", expected: Iterable[str] | None = None
             ) -> dict[str, list[dict]]:
    """Per test file, each test case: id, outcome, seconds, message."""
    expected_set = set(expected) if expected is not None else None
    by_file: dict[str, list[dict]] = {}
    for case in ET.parse(report).getroot().iter("testcase"):
        path, class_suffix = _resolve_case_path(case, prefix=prefix, expected=expected_set)
        outcome, message = "passed", ""
        for kind in ("failure", "error", "skipped"):
            node = case.find(kind)
            if node is not None:
                outcome = {"failure": "failed", "error": "error", "skipped": "skipped"}[kind]
                message = (node.get("message") or "").splitlines()[0][:300] if node.get("message") else ""
                break
        name = case.get("name") or ""
        node_id = f"{path}::{class_suffix}::{name}" if class_suffix else f"{path}::{name}"
        by_file.setdefault(path, []).append({
            "id": node_id, "outcome": outcome,
            "seconds": float(case.get("time") or 0), "message": message})
    return by_file


def summarize(path: str, cases: list[dict], seconds: float, status: str = "", *,
              allow_empty: str | None = None, allow_all_skipped: str | None = None) -> dict:
    counts = {k: sum(c["outcome"] == k for c in cases) for k in ("passed", "failed", "error", "skipped")}
    allow_reason = None
    if status:
        resolved_status = status
    elif counts["failed"] + counts["error"]:
        resolved_status = "fail"
    elif not cases:
        if allow_empty:
            resolved_status = "ok"
            allow_reason = allow_empty
        else:
            resolved_status = "no tests"
    elif counts["passed"] == 0 and counts["skipped"] > 0:
        if allow_all_skipped:
            resolved_status = "ok"
            allow_reason = allow_all_skipped
        else:
            resolved_status = "all skipped"
    else:
        resolved_status = "ok"
    record = {
        "file": path,
        "status": resolved_status,
        "seconds": round(seconds, 1),
        **counts,
        "failures": [{"id": c["id"], "outcome": c["outcome"], "message": message_of(c)}
                     for c in cases if c["outcome"] in ("failed", "error")],
        "skips": [{"id": c["id"], "message": message_of(c)}
                  for c in cases if c["outcome"] == "skipped"],
    }
    if allow_reason:
        record["allow_reason"] = allow_reason
    return record


def message_of(case: dict) -> str:
    return case["message"]


def _parse_report(report: Path, prefix: str, expected: list[str]) -> dict[str, list[dict]] | None:
    if not report.exists():
        return None
    try:
        return outcomes(report, prefix=prefix, expected=expected)
    except ET.ParseError:
        return None


def _has_recorded_failure(found: dict[str, list[dict]]) -> bool:
    return any(c["outcome"] in ("failed", "error") for cases in found.values() for c in cases)


def _record_parsed_batch(chunk: list[str], found: dict[str, list[dict]], seconds: float | None,
                         code: object, tail: str, allow_empty: dict[str, str],
                         allow_all_skipped: dict[str, str]) -> list[dict]:
    chunk_set = set(chunk)
    merged = {k: list(v) for k, v in found.items()}
    if len(chunk) == 1 and "" in merged:
        merged.setdefault(chunk[0], []).extend(merged.pop(""))
    records: list[dict] = []
    for f in chunk:
        cases = merged.get(f, [])
        elapsed = seconds if seconds is not None else sum(c["seconds"] for c in cases)
        rec = summarize(f, cases, elapsed, allow_empty=allow_empty.get(f),
                        allow_all_skipped=allow_all_skipped.get(f))
        if len(chunk) == 1 and code not in (0, 5) and not _has_recorded_failure(merged) and rec["status"] == "ok":
            rec["status"] = f"fail (exit {code})"
            rec["tail"] = tail.splitlines()[-15:]
        records.append(rec)
    for extra_path, extra_cases in sorted((p, cs) for p, cs in merged.items() if p not in chunk_set):
        has_err = any(c["outcome"] in ("failed", "error") for c in extra_cases)
        records.append(summarize(extra_path or "<unmatched>", extra_cases,
                                 sum(c["seconds"] for c in extra_cases),
                                 status="" if has_err else "unmatched"))
    return records


def compare_skips(current: list[dict], baseline: list[dict]) -> dict:
    """Compare skipped tests between ``current`` and ``baseline`` results records."""
    cur_by_file = {r["file"]: r for r in current}
    base_by_file = {r["file"]: r for r in baseline}
    added_skips: dict[str, dict] = {}
    removed_skips: dict[str, dict] = {}
    new_all_skipped: list[str] = []
    for path in sorted(set(cur_by_file) | set(base_by_file)):
        cur = cur_by_file.get(path)
        base = base_by_file.get(path)
        cur_count = cur.get("skipped", 0) if cur else 0
        base_count = base.get("skipped", 0) if base else 0
        cur_skips = {s["id"]: s.get("message", "") for s in (cur.get("skips", []) if cur else [])}
        base_skips = {s["id"]: s.get("message", "") for s in (base.get("skips", []) if base else [])}
        new_ids = sorted(set(cur_skips) - set(base_skips))
        gone_ids = sorted(set(base_skips) - set(cur_skips))
        if cur_count > base_count or (base and base.get("skips") is not None and new_ids):
            added_skips[path] = {
                "delta": cur_count - base_count,
                "skips": [{"id": tid, "message": cur_skips[tid]} for tid in new_ids] if new_ids else [],
            }
        if cur_count < base_count or (cur and cur.get("skips") is not None and gone_ids):
            removed_skips[path] = {"delta": cur_count - base_count, "ids": gone_ids}
        cur_all_skip = bool(cur and cur.get("passed", 0) == 0 and cur_count > 0)
        base_all_skip = bool(base and base.get("passed", 0) == 0 and base_count > 0)
        if cur_all_skip and not base_all_skip:
            new_all_skipped.append(path)
    total_base = sum(r.get("skipped", 0) for r in baseline)
    total_cur = sum(r.get("skipped", 0) for r in current)
    return {
        "total_baseline_skipped": total_base,
        "total_current_skipped": total_cur,
        "total_delta": total_cur - total_base,
        "added_skips": added_skips,
        "removed_skips": removed_skips,
        "new_all_skipped": new_all_skipped,
    }


def _record_single_file(f: str, code: object, report: Path, seconds: float, tail: str,
                        prefix: str, allow_empty: dict[str, str], allow_all_skipped: dict[str, str],
                        found: dict[str, list[dict]] | None = None) -> tuple[list[dict], str]:
    if found is None and code in (0, 1, 5):
        found = _parse_report(report, prefix, [f])
    if found is not None:
        batch_recs = _record_parsed_batch(
            [f], found, seconds, code, tail, allow_empty, allow_all_skipped)
        return batch_recs, batch_recs[0]["status"]
    if code == 5:
        rec = summarize(f, [], seconds, allow_empty=allow_empty.get(f))
        return [rec], rec["status"]
    status = ("timeout" if code == "timeout"
              else (f"crash (corrupt xml, exit {code})"
                    if code in (0, 1, 5) and report.exists() else f"crash (exit {code})"))
    return [{**summarize(f, [], seconds, status), "tail": tail.splitlines()[-15:]}], status


def _parse_args(argv: tuple[str, ...]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="release_test_runner.py")
    parser.add_argument("manifest")
    parser.add_argument("out_dir")
    parser.add_argument("--baseline", default=None)
    return parser.parse_args(list(argv))


def main(*argv: str) -> int:
    args = _parse_args(argv)
    manifest = json.loads(Path(args.manifest).read_text())
    files = sorted(manifest["files"])
    DESELECT[:] = sorted(manifest.get("deselect", {}))
    allow_empty = dict(manifest.get("allow_empty", {}))
    allow_all_skipped = dict(manifest.get("allow_all_skipped", {}))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    # pytest creates --basetemp itself but not its parent.
    Path(BASETEMP).mkdir(parents=True, exist_ok=True)
    results: list[dict] = []
    groups = [
        (False, "", [f for f in files if not f.startswith(PKG_PREFIX)]),
        (True, PKG_PREFIX, [f for f in files if f.startswith(PKG_PREFIX)]),
    ]
    chunk_id = 0
    for is_pkg, prefix, group_files in groups:
        if not group_files:
            continue
        group_cwd = root_for_group(is_pkg)
        for start in range(0, len(group_files), CHUNK):
            batch = group_files[start:start + CHUNK]
            chunk = [f for f in batch if (group_cwd / to_local(f, is_pkg)).exists()]
            results += [summarize(f, [], 0, "missing") for f in batch
                        if not (group_cwd / to_local(f, is_pkg)).exists()]
            if not chunk:
                continue
            tag = f"chunk{chunk_id:03d}"
            chunk_id += 1
            code, report, seconds, tail = pytest(chunk, out, tag, CHUNK_TIMEOUT, cwd=group_cwd, prefix=prefix)
            found = _parse_report(report, prefix, chunk) if code in (0, 1, 5) else None
            chunk_trustworthy = found is not None and not (code == 1 and not _has_recorded_failure(found))
            if chunk_trustworthy:
                results.extend(_record_parsed_batch(
                    chunk, found, seconds if len(chunk) == 1 else None,
                    code, tail, allow_empty, allow_all_skipped))
                print(f"chunk {tag[5:]}: exit {code}, {seconds:.0f} s", flush=True)
                continue
            if len(chunk) == 1:
                batch_recs, _ = _record_single_file(
                    chunk[0], code, report, seconds, tail, prefix,
                    allow_empty, allow_all_skipped, found=found)
                results.extend(batch_recs)
                print(f"chunk {tag[5:]}: exit {code}, {seconds:.0f} s", flush=True)
                continue
            print(f"chunk {tag[5:]}: exit {code} after {seconds:.0f} s; rerunning file by file",
                  flush=True)
            for index, f in enumerate(chunk):
                code, report, seconds, tail = pytest([f], out, f"{tag}-{index:02d}",
                                                     FILE_TIMEOUT, cwd=group_cwd, prefix=prefix)
                batch_recs, file_status = _record_single_file(
                    f, code, report, seconds, tail, prefix, allow_empty, allow_all_skipped)
                results.extend(batch_recs)
                print(f"  {f}: {file_status} ({seconds:.0f} s)", flush=True)
    with (out / "results.jsonl").open("w") as handle:
        for record in results:
            handle.write(json.dumps(record) + "\n")
    totals = {k: sum(r[k] for r in results) for k in ("passed", "failed", "error", "skipped")}
    broken = [r for r in results if r["status"] != "ok"]
    print(f"\n{len(results)} files, {sum(r['seconds'] for r in results):.0f} s of tests; "
          f"{len(broken)} files not ok: " + ", ".join(
              f"{s}: {sum(r['status'] == s for r in broken)}" for s in sorted({r['status'] for r in broken})))
    for record in results:
        for failure in record["failures"]:
            print(f"{'FAILED' if failure['outcome'] == 'failed' else 'ERROR'} {failure['id']} - "
                  f"{failure['message'][:200]}")
        if record["status"] != "ok" and not record["failures"]:
            print(f"ERROR {record['file']} - {record['status']}")
    if args.baseline:
        baseline_records = [json.loads(line) for line in Path(args.baseline).read_text().splitlines() if line]
        delta = compare_skips(results, baseline_records)
        (out / "skip_delta.json").write_text(json.dumps(delta, indent=2, sort_keys=True) + "\n")
        print(f"skip delta: {delta['total_delta']:+d} "
              f"(added in {len(delta['added_skips'])} files, "
              f"removed in {len(delta['removed_skips'])} files, "
              f"new all-skipped: {len(delta['new_all_skipped'])})")
    # As pytest's summary: zero counts are left out (the lab's verdict reads "N failed").
    print(", ".join(f"{totals[k]} {name}" for k, name in (
        ("failed", "failed"), ("passed", "passed"), ("skipped", "skipped"), ("error", "errors"))
        if totals[k]) or "no tests ran")
    return 0 if not broken else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
