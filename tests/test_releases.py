"""Each release's frozen recipe is what it qualified, and production is the newest release.

A promotion adds ``releases/<name>/`` (the recipe and its lock, never edited afterwards) and a
baseline manifest naming them, the arm each shape qualified on, and any change made to the
recipe after the release. No test names a release: these checks read the manifests."""

import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

import recipe  # noqa: E402
import render_docs  # noqa: E402
from test_recipe import RENDERED, REPORTING_ARGS, host_mounts, load_spark  # noqa: E402

# What names a configuration rather than what it serves.
NAMING = ("promoted_baseline", "upstreams_config", "benchmark_reference", "shape", "notes")


def load(path: str) -> dict:
    return json.loads((ROOT / path).read_text())


def releases() -> dict[str, dict]:
    """The baseline manifests that freeze their recipe, by manifest name."""
    out = {}
    for path in sorted((ROOT / "manifests/baselines").glob("*.json")):
        manifest = json.loads(path.read_text())
        if "recipe" in manifest:
            out[path.stem] = manifest
    return out


def serving(cluster: dict) -> dict:
    out = {k: v for k, v in host_mounts(cluster).items() if k not in NAMING}
    out["environment"] = {k: v for k, v in out["environment"].items() if k not in RENDERED}
    return out


class ReleaseTest(unittest.TestCase):
    def setUp(self):
        self.releases = releases()
        self.spark = load_spark()

    def test_each_release_is_its_qualified_arms(self):
        """At each shape it qualified, a release's recipe resolves to the arm it was measured
        on, apart from the names, the fabric settings sparknet renders from the node map, the
        release tag of the same image, and the changes its manifest records after release."""
        self.assertTrue(self.releases)
        for name, manifest in self.releases.items():
            frozen = load(manifest["recipe"])
            self.assertEqual(frozen["promoted_baseline"], name)
            self.assertEqual(frozen["container"]["image"], manifest["image_tag"], name)
            self.assertTrue(manifest["qualified_arms"], name)
            for shape, arm_path in manifest["qualified_arms"].items():
                with self.subTest(release=name, shape=shape):
                    arm = self.spark.read_cluster(arm_path)
                    if arm["container"]["image"] != manifest["image_tag"]:
                        self.assertEqual(arm["container"]["image"], manifest["build"]["built_as"])
                        arm["container"]["image"] = manifest["image_tag"]
                    for change in manifest.get("changed_after_release", []):
                        self.assertTrue(change["why"])
                        if shape in change["shapes"]:
                            arm = recipe.overlay({"extends": {}, **change["overlay"]}, arm)
                    self.assertEqual(serving(recipe.resolve(frozen, shape)), serving(arm))

    def test_each_release_is_frozen_with_its_lock(self):
        for name, manifest in self.releases.items():
            directory = Path(manifest["recipe"]).parent
            frozen = load(manifest["recipe"])
            self.assertEqual(frozen["upstreams_config"], f"{directory}/upstreams.lock.json", name)
            self.assertEqual(load(frozen["upstreams_config"])["generated_from_baseline"], name)
            references = {entry.get("benchmark_reference") for entry in frozen["shapes"].values()}
            self.assertIn(manifest["benchmark_reference"], references, name)

    def test_production_is_the_newest_release(self):
        """The newest release's copies plus explicitly recorded image-admission and reporting defaults."""
        production = load("config/cluster.json")
        manifest = self.releases[production["promoted_baseline"]]
        self.assertEqual(max(self.releases, key=lambda n: self.releases[n]["captured_at"]),
                         production["promoted_baseline"])
        frozen = load(manifest["recipe"])
        for path in sorted((ROOT / "manifests/runtime-defaults").glob("*.json")):
            change = json.loads(path.read_text())
            self.assertIn(change["baseline"], self.releases)
            self.assertTrue(change["reason"])
            self.assertTrue(change["qualification"])
            self.assertTrue(change.get("serve_options") or change.get("serve_flags_added")
                            or change.get("site_fields"))
            if change["baseline"] != production["promoted_baseline"]:
                continue
            for flag, values in change.get("serve_options", {}).items():
                # Defaults may change admission limits or reporting flags, never
                # silently replace a released model, image, source lock or numerical setting.
                self.assertEqual(flag, "--limit-mm-per-prompt")
                self.assertEqual(set(json.loads(values["after"])), {"image"})
                count = json.loads(values["after"])["image"]
                self.assertIs(type(count), int)
                self.assertGreaterEqual(count, 0)
                index = frozen["serve_args"].index(flag) + 1
                self.assertEqual(frozen["serve_args"][index], values["before"])
                frozen["serve_args"][index] = values["after"]
            for field, values in change.get("site_fields", {}).items():
                # Where a site keeps its files, never what the release serves.
                self.assertEqual(field, "host.home")
                self.assertEqual(frozen["host"]["home"], values["before"])
                frozen["host"]["home"] = values["after"]
            for entry in change.get("serve_flags_added", []):
                flag = entry["flag"]
                self.assertIn(flag, REPORTING_ARGS)
                self.assertNotIn(flag, frozen["serve_args"])
                after_index = frozen["serve_args"].index(entry["after"])
                frozen["serve_args"].insert(after_index + 1, flag)
        self.assertEqual({k: v for k, v in production.items() if k != "upstreams_config"},
                         {k: v for k, v in frozen.items() if k != "upstreams_config"})
        self.assertNotIn("upstreams_config", production)
        self.assertEqual(load("upstreams.lock.json"), load(frozen["upstreams_config"]))

    def test_each_release_follows_the_one_it_names(self):
        for name, manifest in self.releases.items():
            previous = manifest.get("previous_baseline")
            if previous in self.releases:
                self.assertLess(self.releases[previous]["captured_at"], manifest["captured_at"], name)

    def test_generated_docs_and_pages_match_manifests(self):
        """README.md, docs/current-state.md, TODO.md, and docs/index.html stay in sync with
        config/cluster.json, upstreams.lock.json, and manifests/."""
        self.assertEqual(render_docs.main(["--check"]), 0)

        data = render_docs.collect_manifest_data()
        production = load("config/cluster.json")
        upstreams_lock = load("upstreams.lock.json")
        self.assertEqual(data["promoted_baseline"], production["promoted_baseline"])
        self.assertEqual(
            [u["patch_count"] for u in data["upstreams"] if u["name"] == "vllm"],
            [upstreams_lock["sources"]["vllm"]["patch_count"]],
        )
        self.assertEqual(
            [s["name"] for s in data["shapes"]],
            list(production["shapes"].keys()),
        )
        for s in data["shapes"]:
            if s["benchmark_reference"]:
                steady_guard = float(s.get("steady_memguard_gib", 3.0))
                self.assertIsNotNone(s["memory"], s["name"])
                self.assertGreater(s["memory"]["head_min_available_gib"], steady_guard + 1.0, s["name"])
                self.assertGreater(s["memory"]["worker_min_available_gib"], steady_guard + 1.0, s["name"])
                self.assertGreater(s["memory"]["headroom_above_steady_guard_gib"], 1.0, s["name"])
                self.assertEqual(s["memory"]["max_swap_growth_gib"], 0.0, s["name"])
            else:
                self.assertIsNone(s["memory"], s["name"])
        # A pipeline-parallel shape says so, and its reference run is filed under it, not under
        # the tensor-parallel shape that has the same Sparks and fabric.
        for s in data["shapes"]:
            self.assertEqual(s["pipeline_parallel_size"], 2 if s["name"].startswith("pp2-") else 1, s["name"])
        by_path = {b["path"]: b for b in data["benchmarks"]}
        for s in data["shapes"]:
            if s["pipeline_parallel_size"] > 1 and s["benchmark_reference"]:
                self.assertEqual(by_path[s["benchmark_reference"]]["shape"], s["name"])
                self.assertEqual(by_path[s["benchmark_reference"]]["release"], s["qualified_release"])
        suite_dirs = sorted(
            p.name
            for p in (ROOT / "manifests/suites").iterdir()
            if p.is_dir() and not p.name.endswith(("-single-stream", "-sampled", "-c32"))
        )
        self.assertEqual([s["id"] for s in data["suites"]], suite_dirs)

        with tempfile.TemporaryDirectory() as tmp:
            site_dir = Path(tmp) / "site"
            self.assertEqual(render_docs.main(["--site-dir", str(site_dir)]), 0)
            self.assertTrue((site_dir / "index.html").is_file())
            self.assertTrue((site_dir / ".nojekyll").is_file())
            self.assertTrue((site_dir / "data.json").is_file())
            site_data = json.loads((site_dir / "data.json").read_text())
            self.assertEqual(site_data["promoted_baseline"], production["promoted_baseline"])
            # Every shape the page can select has its own address: its own link-preview card, then
            # on to the page with the shape selected. A later variant of a layout has none.
            linked = [s["name"] for s in render_docs.site_link_shapes(data)]
            self.assertIn(production["default_shape"], linked)
            self.assertNotIn("tp3-triangle-4k", linked)
            self.assertEqual(
                sorted(p.parent.name for p in site_dir.glob("*/index.html")),
                sorted(linked),
            )
            self.assertEqual(sorted(p.stem for p in (site_dir / "og").glob("*.png")), sorted(linked))
            for name in linked:
                shape_page = (site_dir / name / "index.html").read_text()
                self.assertNotIn("__", shape_page, name)
                self.assertIn(f'<meta property="og:url" content="https://switchle.ss/{name}/">', shape_page)
                self.assertRegex(
                    shape_page,
                    rf'<meta name="twitter:image" content="https://switchle\.ss/og/{name}\.png\?v=[0-9a-f]{{10}}">',
                )
                self.assertIn(f'location.replace("../?shape={name}" + location.hash)', shape_page)
                # A crawler that followed a refresh would read the page's card, not the shape's.
                self.assertNotIn("http-equiv", shape_page)
            html_text = (site_dir / "index.html").read_text()
            self.assertNotIn("__SPARK_RANGE__", html_text)
            self.assertIn("one to eight DGX Sparks", html_text)
            match = re.search(
                r'<script id="manifest-data" type="application/json">\s*(.*?)\s*</script>',
                html_text,
                re.S,
            )
            self.assertIsNotNone(match)
            embedded = json.loads(match.group(1))
            self.assertEqual(embedded["promoted_baseline"], production["promoted_baseline"])
            self.assertEqual(len(embedded["suites"]), len(suite_dirs))
            self.assertIn("benchmarks", embedded)
            bench_by_path = {b["path"]: b for b in embedded["benchmarks"]}
            suite_by_path = {s["path"]: s for s in embedded["suites"]}
            suite_by_id = {s["id"]: s for s in embedded["suites"]}
            for s in embedded["shapes"]:
                ref = s.get("benchmark_reference")
                if not ref:
                    continue
                if ref.endswith(".json"):
                    self.assertIn(ref, bench_by_path, s["name"])
                rec = (
                    suite_by_path.get(ref)
                    or suite_by_id.get(f"{embedded['promoted_baseline']}-{s['name']}")
                    or bench_by_path.get(ref)
                )
                self.assertIsNotNone(rec, f"missing site benchmark/suite for {s['name']}")
                self.assertIn("c1", rec["runs"], s["name"])
                self.assertTrue(rec["prefill"], f"missing prefill points for {s['name']}")

    def test_active_release_headers_and_doctor_docs_match_code(self):
        """Production release headers stay derived from manifests and doctor.md matches actual checks."""
        production = load("config/cluster.json")
        promoted = production["promoted_baseline"]
        short_name = render_docs._short_release_name(promoted)

        current_state = (ROOT / "docs/current-state.md").read_text(encoding="utf-8")
        lead_match = re.search(r"Production is \*\*([^\*]+)\*\*", current_state)
        self.assertIsNotNone(lead_match, "docs/current-state.md must state active production release")
        self.assertEqual(lead_match.group(1), short_name)
        self.assertIn("<!-- BEGIN GENERATED: current-release-header -->", current_state)

        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        baseline_sec = readme.split("## Current baseline", 1)[1].split("## Performance", 1)[0]
        self.assertIn(f"manifests/baselines/{promoted}.json", baseline_sec)
        self.assertIn("<!-- BEGIN GENERATED: current-baseline-lead -->", baseline_sec)
        history_sec = readme.split("## Release history", 1)[1]
        self.assertIn(f"**{short_name}** *(production)*", history_sec)

        doctor_doc = (ROOT / "docs/doctor.md").read_text(encoding="utf-8")
        for obsolete in ("AC7.1", "deepseek-v4.1-flash-looping", "spark_ds41.model.loop", "### Loop adapter"):
            self.assertNotIn(obsolete, doctor_doc, f"docs/doctor.md still documents removed feature {obsolete!r}")
        self.assertNotIn(
            "verifies every shard and pinned sha256 digest",
            doctor_doc,
            "docs/doctor.md must not claim model shards are sha256-hashed",
        )

    def test_configured_vs_qualified_shapes_and_qualification_record_validation(self):
        """Report configured offline shapes separately from hardware-qualified shapes and validate receipts."""
        data = render_docs.collect_manifest_data()
        self.assertEqual(data["configured_shape_count"], 16)
        self.assertEqual(data["qualified_shape_count"], 15)
        self.assertEqual(data["unqualified_shapes"], ["pp2-tp4-switched"])
        self.assertEqual(len(data["carryover_qualified_shapes"]), 15)

        # Current frozen releases pass qualification validation with documented carryovers/override preserved.
        for name, manifest in self.releases.items():
            frozen = load(manifest["recipe"])
            with self.subTest(release=name):
                self.assertEqual(render_docs.qualification_record_problems(name, manifest, frozen), [])

        # Synthetic new baseline checks: missing, empty, mismatched receipts, unqualified shape in qualified_arms,
        # and < 2 boots for a new release comparison must all be rejected.
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            prod = load("config/cluster.json")
            base_manifest = json.loads(json.dumps(self.releases[prod["promoted_baseline"]]))
            base_manifest["captured_at"] = "20261220T120000Z"
            base_manifest["qualified_arms"] = {"tp4-ring": base_manifest["qualified_arms"]["tp4-ring"]}
            new_recipe = json.loads(json.dumps(prod))
            new_recipe["shapes"] = {
                "tp4-ring": recipe.shape_entry(prod, "tp4-ring"),
                "pp2-tp4-switched": recipe.shape_entry(prod, "pp2-tp4-switched"),
            }

            # 1. Missing receipt
            bad_missing = json.loads(json.dumps(new_recipe))
            bad_missing["shapes"]["tp4-ring"]["benchmark_reference"] = "manifests/benchmarks/does-not-exist.json"
            probs = render_docs.qualification_record_problems(
                "2026-12-20-spark-ds41f-1220", base_manifest, bad_missing, root=tmp_root
            )
            self.assertTrue(any("missing" in p for p in probs), probs)

            # 2. Empty receipt file
            empty_rel = "manifests/benchmarks/empty.json"
            (tmp_root / empty_rel).parent.mkdir(parents=True, exist_ok=True)
            (tmp_root / empty_rel).write_text("", encoding="utf-8")
            bad_empty = json.loads(json.dumps(new_recipe))
            bad_empty["shapes"]["tp4-ring"]["benchmark_reference"] = empty_rel
            probs = render_docs.qualification_record_problems(
                "2026-12-20-spark-ds41f-1220", base_manifest, bad_empty, root=tmp_root
            )
            self.assertTrue(any("empty" in p for p in probs), probs)

            # 3. Mismatched node count / transport receipt
            mismatch_rel = "manifests/benchmarks/wrong-shape.json"
            (tmp_root / mismatch_rel).write_text(
                json.dumps({"identity": {"nodes": 3, "transport": "oneshot-direct", "kernel_backend": "tilelang"}}),
                encoding="utf-8",
            )
            bad_mismatch = json.loads(json.dumps(new_recipe))
            bad_mismatch["shapes"]["tp4-ring"]["benchmark_reference"] = mismatch_rel
            probs = render_docs.qualification_record_problems(
                "2026-12-20-spark-ds41f-1220", base_manifest, bad_mismatch, root=tmp_root
            )
            self.assertTrue(any("mismatch" in p for p in probs), probs)

            # 4. Counting pp2-tp4-switched in qualified_arms without a receipt in a new baseline
            valid_rel = "manifests/benchmarks/tp4-ok.json"
            (tmp_root / valid_rel).write_text(
                json.dumps({"identity": {"nodes": 4, "transport": "oneshot-ring4", "kernel_backend": "tilelang"}}),
                encoding="utf-8",
            )
            good_recipe = json.loads(json.dumps(new_recipe))
            good_recipe["shapes"]["tp4-ring"]["benchmark_reference"] = valid_rel
            bad_qual = json.loads(json.dumps(base_manifest))
            bad_qual["qualified_arms"]["pp2-tp4-switched"] = "experiments/x/pp2-tp4.json"
            probs = render_docs.qualification_record_problems(
                "2026-12-20-spark-ds41f-1220", bad_qual, good_recipe, root=tmp_root
            )
            self.assertTrue(any("pp2-tp4-switched" in p and "benchmark_reference" in p for p in probs), probs)

            # 5. New release comparison with < 2 boots fails
            one_boot_manifest = json.loads(json.dumps(base_manifest))
            one_boot_manifest["comparison_boots"] = 1
            probs = render_docs.qualification_record_problems(
                "2026-12-20-spark-ds41f-1220", one_boot_manifest, good_recipe, root=tmp_root
            )
            self.assertTrue(any("2 boots" in p for p in probs), probs)

            # Valid new baseline with matching receipt and 2 boots passes cleanly
            good_manifest = json.loads(json.dumps(base_manifest))
            good_manifest["comparison_boots"] = 2
            self.assertEqual(
                render_docs.qualification_record_problems(
                    "2026-12-20-spark-ds41f-1220", good_manifest, good_recipe, root=tmp_root
                ),
                [],
            )


if __name__ == "__main__":
    unittest.main()
