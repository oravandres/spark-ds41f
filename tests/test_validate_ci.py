"""CI JSON validation and patch-stack trigger tests."""
import importlib.util
import shutil
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_validate_ci():
    path = ROOT / "scripts/validate_ci.py"
    spec = importlib.util.spec_from_file_location("validate_ci", path)
    if spec is None or spec.loader is None:
        raise FileNotFoundError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ValidateJsonTest(unittest.TestCase):
    def test_repo_json_passes_and_counts_legacy_exceptions(self):
        mod = _load_validate_ci()
        result = mod.validate_json(ROOT)
        self.assertEqual(result["errors"], [], f"unexpected JSON errors: {result['errors'][:5]}")
        self.assertGreaterEqual(result["total"], 15000)
        self.assertEqual(result["jsonl"], 55)
        self.assertEqual(result["pinned_non_json"], 3)

    def test_rejects_bad_jsonl_line_mutated_exception_and_broken_config(self):
        mod = _load_validate_ci()
        jsonl_rel = next(iter(sorted(mod.LEGACY_JSONL_PATHS)))
        pinned_rel = next(iter(sorted(mod.LEGACY_NON_JSON_DIGESTS)))

        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            # Good baseline copy with one valid config, one valid legacy JSONL, one exact pinned file.
            (tmp / "config").mkdir(parents=True)
            (tmp / "manifests").mkdir(parents=True)
            (tmp / "experiments").mkdir(parents=True)
            (tmp / "config/ok.json").write_text('{"ok": true}\n')
            dst_jsonl = tmp / jsonl_rel
            dst_jsonl.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / jsonl_rel, dst_jsonl)
            dst_pinned = tmp / pinned_rel
            dst_pinned.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / pinned_rel, dst_pinned)

            clean = mod.validate_json(tmp)
            self.assertEqual(clean["errors"], [])
            self.assertEqual((clean["jsonl"], clean["pinned_non_json"]), (1, 1))

            # 1. Corrupt line inside an allowlisted legacy JSONL stream must fail.
            dst_jsonl.write_text(dst_jsonl.read_text() + "{not valid json\n")
            res_jsonl = mod.validate_json(tmp)
            self.assertEqual([p for p, _ in res_jsonl["errors"]], [jsonl_rel])
            shutil.copyfile(ROOT / jsonl_rel, dst_jsonl)

            # 2. Mutating a pinned legacy non-JSON exception must fail.
            dst_pinned.write_bytes(dst_pinned.read_bytes() + b"x")
            res_pin = mod.validate_json(tmp)
            self.assertEqual([p for p, _ in res_pin["errors"]], [pinned_rel])
            shutil.copyfile(ROOT / pinned_rel, dst_pinned)

            # 3. A new malformed config file must fail.
            (tmp / "config/broken.json").write_text('{"a": 1}\n{"b": 2}\n')
            res_cfg = mod.validate_json(tmp)
            self.assertEqual([p for p, _ in res_cfg["errors"]], ["config/broken.json"])


class PatchTriggerTest(unittest.TestCase):
    def test_triggers_on_active_nested_series_helpers_and_lock(self):
        mod = _load_validate_ci()
        must_trigger = [
            "experiments/2026-10-26-spark-ds41f-candidate/candidate-83/vllm/series",
            "experiments/2026-10-26-spark-ds41f-candidate/candidate-83/vllm/0001-test.patch",
            "experiments/2026-10-26-spark-ds41f-candidate/candidate-83/nccl/series",
            "experiments/2026-10-26-spark-ds41f-candidate/candidate-83/tilelang/series",
            "experiments/2026-10-26-spark-ds41f-candidate/candidate-83/sparknet/series",
            "experiments/2026-10-26-spark-ds41f-candidate/1107/tilelang/0001-sm120-mxf8f6f4-block-scaled-mma.patch",
            "experiments/2026-10-03-balanced-policy/test-policy.py",
            "patches/vllm/series",
            "upstreams.lock.json",
            "bin/spark",
            "spark_ds41f/build.py",
            "scripts/example_site.py",
            "scripts/validate_ci.py",
            ".github/workflows/validate.yml",
        ]
        for path in must_trigger:
            self.assertEqual(mod.matching_patch_triggers([path], root=ROOT), [path], path)

    def test_ignores_unrelated_receipts_docs_and_near_misses(self):
        mod = _load_validate_ci()
        must_ignore = [
            "experiments/2026-10-26-spark-ds41f-candidate/candidate-83/receipts/tp4-ring/gate.json",
            "experiments/2026-10-26-spark-ds41f-candidate/candidate-83/receipts/vllm_summary.json",
            "experiments/2026-10-26-spark-ds41f-candidate/candidate-83/README.md",
            "docs/testing.md",
            "tests/test_validate_ci.py",
            "spark_ds41f/bench.py",
        ]
        for path in must_ignore:
            self.assertEqual(mod.matching_patch_triggers([path], root=ROOT), [], path)

    def test_workflow_wires_validate_ci_script(self):
        workflow = (ROOT / ".github/workflows/validate.yml").read_text()
        self.assertIn("scripts/validate_ci.py json", workflow)
        self.assertIn("scripts/validate_ci.py patch-trigger", workflow)


if __name__ == "__main__":
    unittest.main()
