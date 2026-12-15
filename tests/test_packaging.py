"""Out-of-checkout installation tests for pyproject.toml console scripts."""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _install_package_copy(target: Path) -> tuple[Path, dict[str, Path]]:
    """Install only the wheel-included spark_ds41f package and pyproject console scripts."""
    meta = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    site = target / "site-packages"
    bin_dir = target / "bin"
    site.mkdir(parents=True)
    bin_dir.mkdir(parents=True)
    shutil.copytree(
        ROOT / "spark_ds41f",
        site / "spark_ds41f",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    scripts: dict[str, Path] = {}
    for name, entry in meta["project"]["scripts"].items():
        module_name, func_name = entry.split(":", 1)
        script = bin_dir / name
        script.write_text(
            f"#!{sys.executable}\n"
            f"import sys\n"
            f"sys.path.insert(0, {str(site)!r})\n"
            f"from {module_name} import {func_name}\n"
            f"raise SystemExit({func_name}())\n",
            encoding="utf-8",
        )
        script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        scripts[name] = script
    return site, scripts


class InstalledPackagingTest(unittest.TestCase):
    def _run_entry(
        self,
        script: Path,
        args: list[str],
        *,
        cwd: Path,
        env_overrides: dict[str, str | None] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        env.pop("SPARK_DS41F_ROOT", None)
        if env_overrides:
            for key, value in env_overrides.items():
                if value is None:
                    env.pop(key, None)
                else:
                    env[key] = value
        return subprocess.run(
            [sys.executable, "-I", str(script), *args],
            cwd=str(cwd),
            env=env,
            capture_output=True,
            text=True,
        )

    def test_installed_entrypoints_work_from_inside_checkout_subdir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _, scripts = _install_package_copy(Path(tmp))
            spark_help = self._run_entry(scripts["spark"], ["--help"], cwd=ROOT / "docs")
            self.assertEqual(spark_help.returncode, 0, spark_help.stderr)
            self.assertIn("usage: spark", spark_help.stdout)

            lab_help = self._run_entry(scripts["spark-lab"], ["--help"], cwd=ROOT / "docs")
            self.assertEqual(lab_help.returncode, 0, lab_help.stderr)
            self.assertIn("usage:", lab_help.stdout)

    def test_installed_entrypoints_work_outside_checkout_with_env_var(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            _, scripts = _install_package_copy(tmp_path / "install")
            outside = tmp_path / "outside"
            outside.mkdir()

            spark_help = self._run_entry(
                scripts["spark"],
                ["--help"],
                cwd=outside,
                env_overrides={"SPARK_DS41F_ROOT": str(ROOT)},
            )
            self.assertEqual(spark_help.returncode, 0, spark_help.stderr)
            self.assertIn("usage: spark", spark_help.stdout)

            lab_help = self._run_entry(
                scripts["spark-lab"],
                ["--help"],
                cwd=outside,
                env_overrides={"SPARK_DS41F_ROOT": str(ROOT)},
            )
            self.assertEqual(lab_help.returncode, 0, lab_help.stderr)
            self.assertIn("usage:", lab_help.stdout)

    def test_installed_entrypoints_outside_checkout_fail_explicitly_without_traceback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            _, scripts = _install_package_copy(tmp_path / "install")
            outside = tmp_path / "outside"
            outside.mkdir()

            for name in ("spark", "spark-lab"):
                with self.subTest(entry=name):
                    res = self._run_entry(scripts[name], ["--help"], cwd=outside)
                    self.assertNotEqual(res.returncode, 0)
                    self.assertNotIn("Traceback", res.stderr)
                    self.assertNotIn("ModuleNotFoundError", res.stderr)
                    self.assertIn("SPARK_DS41F_ROOT", res.stderr)
                    self.assertIn("bin/spark", res.stderr)

    def test_invalid_env_var_fails_explicitly_without_traceback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            _, scripts = _install_package_copy(tmp_path / "install")
            empty = tmp_path / "not-a-checkout"
            empty.mkdir()

            res = self._run_entry(
                scripts["spark"],
                ["--help"],
                cwd=empty,
                env_overrides={"SPARK_DS41F_ROOT": str(empty)},
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertNotIn("Traceback", res.stderr)
            self.assertIn("SPARK_DS41F_ROOT", res.stderr)
            self.assertIn("config/cluster.json", res.stderr)


if __name__ == "__main__":
    unittest.main()
