"""Release-test selection and the in-image runner's report parsing."""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_with_pytest_stub(name: str, path: Path):
    """Load a pytest plugin with a scoped stub when pytest is absent or lacks hookimpl."""
    had_pytest = "pytest" in sys.modules
    previous = sys.modules.get("pytest")
    needs_stub = not had_pytest or not callable(getattr(previous, "hookimpl", None))
    if needs_stub:
        stub = type(sys)("pytest")
        stub.hookimpl = lambda **kwargs: (lambda function: function)
        sys.modules["pytest"] = stub
    try:
        return load(name, path)
    finally:
        if needs_stub:
            if had_pytest:
                sys.modules["pytest"] = previous
            else:
                sys.modules.pop("pytest", None)


release_tests = load("release_tests", ROOT / "scripts/release_tests.py")
# The plugin imports pytest only for its hook decorator; the matching rule is plain Python.
offline_skip = load_with_pytest_stub("offline_skip", ROOT / "scripts/release_tests/offline_skip.py")
runner = load("release_test_runner", ROOT / "scripts/release_tests/release_test_runner.py")
# deepseek_models installs its hub cache when imported; a missing checkpoint leaves this
# process's environment alone, so the tests call its functions directly.
_named = os.environ.get("DS41F_SNAPSHOT")
os.environ["DS41F_SNAPSHOT"] = "/nonexistent/ds41f-snapshot"
try:
    deepseek_models = load("deepseek_models", ROOT / "scripts/release_tests/deepseek_models.py")
finally:
    if _named is None:
        os.environ.pop("DS41F_SNAPSHOT", None)
    else:
        os.environ["DS41F_SNAPSHOT"] = _named


class SelectionTest(unittest.TestCase):
    def test_stack_paths(self):
        for path in ("tests/kernels/test_deepseek_v41_tilelang_rope.py",
                     "tests/v1/worker/test_sparknet_roce_health.py",
                     "tests/v1/worker/test_startup_rendezvous.py"):
            self.assertTrue(release_tests.STACK.search(path), path)
        for path in ("tests/models/multimodal/processing/test_common.py",
                     "tests/v1/core/test_scheduler.py"):
            self.assertFalse(release_tests.STACK.search(path), path)

    def test_seam_mirror_candidates_map_vllm_paths(self):
        mirrors = release_tests.seam_mirror_candidates
        self.assertIn("tests/v1/core/test_scheduler.py", mirrors("vllm/v1/core/sched/scheduler.py"))
        self.assertIn("tests/tokenizers_/test_registry.py", mirrors("vllm/tokenizers/registry.py"))
        self.assertIn("tests/utils_/test_torch_utils.py", mirrors("vllm/utils/torch_utils.py"))
        self.assertIn("tests/v1/worker/test_gpu_model_runner.py", mirrors("vllm/v1/worker/gpu/model_runner.py"))
        self.assertIn("tests/v1/spec_decode/test_rejection_sampler.py",
                      mirrors("vllm/v1/worker/gpu/spec_decode/rejection_sampler.py"))
        self.assertIn("tests/entrypoints/serve/utils/test_api_utils.py",
                      mirrors("vllm/entrypoints/serve/utils/api_utils.py"))
        self.assertEqual(mirrors("README.md"), set())

    def test_package_test_files_discovered_under_spark_ds41(self):
        pkg_files = release_tests.package_test_files()
        self.assertTrue(any(p.startswith("packages/spark_ds41/tests/") for p in pkg_files))
        self.assertIn("packages/spark_ds41/tests/test_weightless.py", pkg_files)


class ClassificationTest(unittest.TestCase):
    CONFIG = {
        "gate": {"tests/v1/worker/test_startup_rendezvous.py": "startup liveness"},
        "periodic": {"tests/kernels/test_deepseek_v41_engram_rows.py": "timing-based"},
        "excluded": {"tests/models/qwen4_exp/*": "a model this deployment does not serve",
                     "tests/v1/worker/test_startup_*": "overlaps the gate entry"},
    }

    def test_each_class_and_unclassified(self):
        classify = release_tests.classify
        self.assertEqual(classify("tests/kernels/test_deepseek_v41_engram_rows.py", self.CONFIG),
                         ["periodic"])
        self.assertEqual(classify("tests/models/qwen4_exp/test_qwen_qsa.py", self.CONFIG),
                         ["excluded"])
        self.assertEqual(classify("tests/v1/core/test_scheduler.py", self.CONFIG), [])
        # A gate file that also matches an exclusion is ambiguous, which check reports.
        self.assertEqual(classify("tests/v1/worker/test_startup_rendezvous.py", self.CONFIG),
                         ["gate", "excluded"])

    def test_config_entries_need_reasons_and_exact_gate_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "c.json"
            for broken in ({"gate": {"tests/a.py": ""}, "periodic": {}, "excluded": {}},
                           {"gate": {"tests/*.py": "glob"}, "periodic": {}, "excluded": {}},
                           {"gate": {}, "periodic": {}},
                           {"gate": {"tests/a.py": "x"}, "periodic": {}, "excluded": {},
                            "deselect": {"tests/b.py::test_x": "not a gate file"}},
                           {"gate": {"tests/a.py": "x"}, "periodic": {}, "excluded": {},
                            "deselect": {"tests/a.py": "a whole file"}}):
                path.write_text(__import__("json").dumps(broken))
                with self.assertRaises(ValueError):
                    release_tests.load_config(path)


class BundleTest(unittest.TestCase):
    def test_o_direct_test_directories_are_on_the_node_cache(self):
        """The Engram rows' and the direct loader's tests read with O_DIRECT, which the
        image's overlay filesystem refuses: their files go under /c, the node's cache."""
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "manifest.json"
            manifest.write_text('{"files": []}')
            release_tests.bundle(str(manifest), "image:tag", str(Path(directory) / "bundle"), "label")
            env = __import__("json").loads((Path(directory) / "bundle" / "candidate.json").read_text())["env"]
        self.assertEqual(env["ENGRAM_ROWS_TEST_DIR"], "/c/engram-rows-test")
        self.assertEqual(env["DIRECT_IO_TEST_DIR"], "/c/direct-io-test")

    def test_served_checkpoint_is_mounted_for_the_deepseek_plugin(self):
        """The bundle mounts the recipe's served checkpoint read-only, as serving does, and
        names its snapshot for deepseek_models.py, which the runner loads."""
        recipe = json.loads((ROOT / "config/cluster.json").read_text())
        profile = recipe["models"][recipe["model"]]
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "manifest.json"
            manifest.write_text('{"files": []}')
            release_tests.bundle(str(manifest), "image:tag", str(Path(directory) / "bundle"), "label")
            bundle = Path(directory) / "bundle"
            candidate = json.loads((bundle / "candidate.json").read_text())
            self.assertTrue((bundle / "deepseek_models.py").is_file())
        mounts = dict((destination, source) for source, destination in candidate["mounts"])
        self.assertEqual(mounts["/b/deepseek_models.py"], "deepseek_models.py")
        self.assertEqual(mounts["/hub"], profile["hub"].replace("{home}", "~"))
        self.assertEqual(candidate["env"]["DS41F_SNAPSHOT"], f"/hub/{profile['snapshot']}")
        self.assertIn("deepseek_models", runner.pytest.__code__.co_consts)


class DeepseekModelsTest(unittest.TestCase):
    def snapshot(self, root: Path) -> Path:
        """A hub entry like the served one: snapshot files linking into blobs."""
        repo = root / "models--deepseek-ai--DeepSeek-V4.1-Flash-1017"
        snapshot = repo / "snapshots" / "1bae0e10"
        (repo / "blobs").mkdir(parents=True)
        snapshot.mkdir(parents=True)
        for name in ("config.json", "tokenizer.json", "tokenizer_config.json",
                     "model.safetensors.index.json", "model-00001-of-00048.safetensors"):
            (repo / "blobs" / name).write_text(name)
            (snapshot / name).symlink_to(Path("../../blobs") / name)
        return snapshot

    def test_stand_ins_get_config_and_tokenizer_only(self):
        with tempfile.TemporaryDirectory() as directory:
            snapshot = self.snapshot(Path(directory) / "hub")
            cache = Path(directory) / "overlay"
            deepseek_models.build_cache(snapshot, cache)
            for repo in deepseek_models.STAND_INS:
                if repo == "deepseek-ai/DeepSeek-V4.1-Flash-1017":
                    continue
                root = deepseek_models.repo_dir(cache, repo)
                self.assertEqual((root / "refs" / "main").read_text(), "1bae0e10")
                files = sorted(p.name for p in (root / "snapshots" / "1bae0e10").iterdir())
                self.assertEqual(files, sorted(deepseek_models.STAND_IN_FILES), repo)
                self.assertEqual((root / "snapshots" / "1bae0e10" / "tokenizer.json").read_text(),
                                 "tokenizer.json")
            served = deepseek_models.repo_dir(cache, deepseek_models.REPO) / "snapshots" / "1bae0e10"
            self.assertEqual(len(list(served.iterdir())), 5)
            self.assertEqual((served / "model-00001-of-00048.safetensors").read_text(),
                             "model-00001-of-00048.safetensors")

    def test_only_deepseek_config_refusals_skip(self):
        refusal = deepseek_models.refusal
        self.assertIn("aligns prefill chunks", refusal(
            "ValueError: aligned prefill chunks need long_prefill_token_threshold (0) plus 16 decode "
            "rows within the 8192-token step budget"))
        self.assertIn("DBO", refusal("ValidationError: Value error, DeepSeek V4.1 Engram does not "
                                     "support DBO or microbatching."))
        self.assertIn("DBO", refusal("ValidationError: Value error, DeepseekV41ForCausalLM Engram does not "
                                     "support DBO or microbatching."))
        self.assertIn("DSpark", refusal("ValidationError: DeepSeek V4.1 has no classic-MTP draft: ..."))
        self.assertIn("TileLang", refusal("ValidationError: Value error, DeepSeek V4.1 requires the tilelang MoE backend"))
        self.assertIn("FP8", refusal("ValidationError: Value error, torch.float32 is not supported for quantization method deepseek_v4_fp8."))
        self.assertIn("multimodal budget", refusal("ValueError: Chunked MM input disabled but max_tokens_per_mm_item (1024) is larger than max_num_batched_tokens (512)."))
        self.assertIn("tokenizer", refusal(
            "ValueError: DeepseekV4VLMultiModalProcessor requires a tokenizer and cannot be "
            "initialized when `skip_tokenizer_init=True`."))
        # A threshold the test did set, and any other failure, stay failures.
        self.assertIsNone(refusal("ValueError: aligned prefill chunks need long_prefill_token_threshold "
                                  "(400) plus 16 decode rows within the 64-token step budget"))
        self.assertIsNone(refusal("AssertionError: assert 2 == 3"))

    def test_snapshot_is_found_in_the_hub_cache_or_named(self):
        with tempfile.TemporaryDirectory() as directory:
            snapshot = self.snapshot(Path(directory) / "hub")
            saved = {name: os.environ.pop(name, None) for name in ("DS41F_SNAPSHOT", "HF_HUB_CACHE")}
            try:
                os.environ["HF_HUB_CACHE"] = str(Path(directory) / "hub")
                self.assertEqual(deepseek_models.find_snapshot(), snapshot)
                os.environ["DS41F_SNAPSHOT"] = str(Path(directory) / "missing")
                self.assertIsNone(deepseek_models.find_snapshot())
                os.environ["DS41F_SNAPSHOT"] = str(snapshot)
                self.assertEqual(deepseek_models.find_snapshot(), snapshot)
                # When 1214 is also present alongside 1017, find_snapshot() prefers 1214.
                repo_1214 = Path(directory) / "hub" / "models--deepseek-ai--DeepSeek-V4.1-Flash-1214"
                snap_1214 = repo_1214 / "snapshots" / "8108c1f4"
                snap_1214.mkdir(parents=True)
                (snap_1214 / "config.json").write_text("{}")
                os.environ.pop("DS41F_SNAPSHOT", None)
                self.assertEqual(deepseek_models.find_snapshot(), snap_1214)
            finally:
                for name, value in saved.items():
                    os.environ.pop(name, None)
                    if value is not None:
                        os.environ[name] = value


class OfflineSkipTest(unittest.TestCase):
    def test_only_missing_resources_skip(self):
        missing = offline_skip.missing_resource
        self.assertEqual(missing("ValueError: 1 validation error for ModelConfig\n  Value error, "
                                 "Invalid repository ID or local directory specified: "
                                 "'facebook/opt-125m'."),
                         "Hugging Face facebook/opt-125m (offline)")
        self.assertEqual(missing("ModuleNotFoundError: No module named 'ray'"),
                         "ray (not in the serving image)")
        self.assertEqual(missing("LocalEntryNotFoundError: Cannot find an appropriate cached snapshot"),
                         "Hugging Face download (offline)")
        self.assertIsNone(missing("ValueError: 1 validation error for ModelConfig\n  Value error, "
                                  "max_model_len must be positive"))
        self.assertIsNone(missing("AssertionError: tensors differ"))
        self.assertEqual(missing("ValidationError: 1 validation error for ParallelConfig\n  Value error, "
                                 "World size (4) is larger than the number of available GPUs (1) in this node."),
                         "4 GPUs (the node has 1)")


class RunnerReportTest(unittest.TestCase):
    def test_junit_outcomes_by_file(self):
        xml = """<testsuites><testsuite>
          <testcase classname="tests.test_a" file="tests/test_a.py" name="test_ok" time="0.5"/>
          <testcase classname="tests.test_a" file="tests/test_a.py" name="test_bad" time="1.0">
            <failure message="AssertionError: no&#10;more">trace</failure></testcase>
          <testcase classname="tests.test_b" name="test_skip" time="0"><skipped message="needs 2 GPUs"/></testcase>
          <testcase classname="tests.test_c" name="" time="0"><error message="collection failed"/></testcase>
        </testsuite></testsuites>"""
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / "r.xml"
            report.write_text(xml)
            found = runner.outcomes(report)
        self.assertEqual(sorted(found), ["tests/test_a.py", "tests/test_b.py", "tests/test_c.py"])
        summary = runner.summarize("tests/test_a.py", found["tests/test_a.py"], 1.5)
        self.assertEqual((summary["status"], summary["passed"], summary["failed"]), ("fail", 1, 1))
        self.assertEqual(summary["failures"][0]["message"], "AssertionError: no")
        self.assertEqual(runner.summarize("tests/test_b.py", found["tests/test_b.py"], 0)["status"], "ok")
        self.assertEqual(found["tests/test_c.py"][0]["outcome"], "error")


class PytestStubIsolationTest(unittest.TestCase):
    def _run_probe(self, code: str) -> subprocess.CompletedProcess:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT)
        return subprocess.run(
            [sys.executable, "-c", textwrap.dedent(code)],
            capture_output=True,
            text=True,
            env=env,
        )

    def test_import_without_pytest_does_not_leave_stub_in_sys_modules(self):
        result = self._run_probe("""
            import importlib.abc, sys

            class BlockPytest(importlib.abc.MetaPathFinder):
                def find_spec(self, fullname, path, target=None):
                    if fullname == "pytest" or fullname.startswith("pytest."):
                        raise ModuleNotFoundError("No module named 'pytest'")
                    return None

            sys.modules.pop("pytest", None)
            sys.meta_path.insert(0, BlockPytest())
            import tests.test_release_tests as mod
            assert "pytest" not in sys.modules, f"leaked pytest stub: {sys.modules.get('pytest')!r}"
            assert mod.offline_skip.missing_resource("ModuleNotFoundError: No module named 'ray'") == (
                "ray (not in the serving image)"
            )
            try:
                import pytest  # noqa: F401
            except ModuleNotFoundError:
                pass
            else:
                raise AssertionError("later import pytest resolved a stub")
        """)
        self.assertEqual(result.returncode, 0, result.stderr or result.stdout)

    def test_import_before_real_pytest_preserves_later_real_import(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "pytest.py").write_text(
                "REAL_PYTEST = True\n"
                "def hookimpl(**kwargs):\n"
                "    return lambda fn: fn\n",
                encoding="utf-8",
            )
            result = self._run_probe(f"""
                import sys
                sys.modules.pop("pytest", None)
                sys.path.insert(0, {directory!r})
                import tests.test_release_tests as mod
                import pytest
                assert getattr(pytest, "REAL_PYTEST", False), f"shadowed real pytest: {{pytest!r}}"
                assert mod.offline_skip.missing_resource("ModuleNotFoundError: No module named 'ray'") == (
                    "ray (not in the serving image)"
                )
            """)
        self.assertEqual(result.returncode, 0, result.stderr or result.stdout)

    def test_preloaded_pytest_module_is_preserved_without_mutation(self):
        result = self._run_probe("""
            import sys, types
            sentinel = types.ModuleType("pytest")
            sentinel.marker = "bare"
            sys.modules["pytest"] = sentinel
            import tests.test_release_tests as mod
            assert sys.modules["pytest"] is sentinel
            assert not hasattr(sentinel, "hookimpl"), "preloaded pytest module was mutated"
            assert mod.offline_skip.missing_resource("ModuleNotFoundError: No module named 'ray'") == (
                "ray (not in the serving image)"
            )
        """)
        self.assertEqual(result.returncode, 0, result.stderr or result.stdout)

    def test_preloaded_pytest_with_hookimpl_is_preserved_and_used(self):
        result = self._run_probe("""
            import sys, types
            calls = []
            real_like = types.ModuleType("pytest")
            def hookimpl(**kwargs):
                calls.append(kwargs)
                return lambda fn: fn
            real_like.hookimpl = hookimpl
            sys.modules["pytest"] = real_like
            import tests.test_release_tests as mod
            assert sys.modules["pytest"] is real_like
            assert sys.modules["pytest"].hookimpl is hookimpl
            assert calls, "preloaded pytest.hookimpl was bypassed"
            assert mod.offline_skip.missing_resource("ModuleNotFoundError: No module named 'ray'") == (
                "ray (not in the serving image)"
            )
        """)
        self.assertEqual(result.returncode, 0, result.stderr or result.stdout)


if __name__ == "__main__":
    unittest.main()
