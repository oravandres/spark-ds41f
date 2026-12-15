"""Isolated disposable-host tests for recovery and provisioning scripts."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _write_exe(directory: Path, name: str, body: str) -> Path:
    path = directory / name
    path.write_text("#!/usr/bin/env bash\n" + textwrap.dedent(body).lstrip(), encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


class HostRecoveryAndProvisioningScriptsTest(unittest.TestCase):
    def test_management_health_uses_cursor_and_handles_interrupted_journal_reads(self) -> None:
        script = ROOT / "host/recovery/spark-management-health"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stub_bin = root / "bin"
            stub_bin.mkdir()
            state_dir = root / "state"
            restarts = root / "restarts.log"
            mode_file = root / "journal_mode"

            _write_exe(stub_bin, "systemctl", f"""
                if [[ "$1" == is-active && "$2" == --quiet && "$3" == ssh.service ]]; then
                  exit 0
                fi
                if [[ "$1" == is-enabled ]]; then
                  exit 1
                fi
                if [[ "$1" == restart ]]; then
                  echo "$2" >> {str(restarts)!r}
                  exit 0
                fi
                exit 0
            """)
            _write_exe(stub_bin, "ss", """
                echo "LISTEN 0 128 0.0.0.0:22 0.0.0.0:*"
            """)
            _write_exe(stub_bin, "logger", """
                exit 0
            """)
            _write_exe(stub_bin, "journalctl", f"""
                cursor_file=""
                while [[ $# -gt 0 ]]; do
                  if [[ "$1" == --cursor-file ]]; then
                    cursor_file="$2"
                    shift 2
                    continue
                  fi
                  shift
                done
                mode=$(cat {str(mode_file)!r})
                prev=""
                if [[ -n "$cursor_file" && -f "$cursor_file" ]]; then
                  prev=$(cat "$cursor_file")
                fi
                if [[ "$mode" == "event1" ]]; then
                  if [[ "$prev" != "c1" ]]; then
                    echo "sshd: beginning MaxStartups throttling"
                  fi
                  [[ -n "$cursor_file" ]] && echo "c1" > "$cursor_file"
                  exit 0
                elif [[ "$mode" == "interrupted" ]]; then
                  # Simulate journal read interrupted after writing a bogus cursor.
                  [[ -n "$cursor_file" ]] && echo "c-corrupt" > "$cursor_file"
                  echo "journal read interrupted" >&2
                  exit 1
                elif [[ "$mode" == "event2" ]]; then
                  if [[ "$prev" == "c1" ]]; then
                    echo "sshd: beginning MaxStartups throttling"
                    [[ -n "$cursor_file" ]] && echo "c2" > "$cursor_file"
                  fi
                  exit 0
                fi
                exit 0
            """)

            env = dict(os.environ)
            env["PATH"] = f"{stub_bin}:{env.get('PATH', '')}"
            env["SPARK_HEALTH_STATE_DIR"] = str(state_dir)

            # 1) First tick sees event1 -> restarts ssh once and records cursor c1.
            mode_file.write_text("event1", encoding="utf-8")
            r1 = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True)
            self.assertEqual(r1.returncode, 0, r1.stderr)
            self.assertEqual(restarts.read_text(encoding="utf-8").splitlines(), ["ssh.service"])

            # 2) Second tick with same journal must NOT re-trigger restart.
            r2 = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True)
            self.assertEqual(r2.returncode, 0, r2.stderr)
            self.assertEqual(restarts.read_text(encoding="utf-8").splitlines(), ["ssh.service"])

            # 3) Interrupted journalctl read must not advance/corrupt the saved cursor or restart ssh.
            mode_file.write_text("interrupted", encoding="utf-8")
            r3 = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True)
            self.assertEqual(r3.returncode, 0, r3.stderr)
            self.assertEqual(restarts.read_text(encoding="utf-8").splitlines(), ["ssh.service"])

            # 4) Recovery tick after interruption still sees cursor c1 and handles event2.
            mode_file.write_text("event2", encoding="utf-8")
            r4 = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True)
            self.assertEqual(r4.returncode, 0, r4.stderr)
            self.assertEqual(restarts.read_text(encoding="utf-8").splitlines(), ["ssh.service", "ssh.service"])

    def test_configure_nvme_sleep_handles_zero_latency_missing_sysfs_and_repeat_runs(self) -> None:
        script = ROOT / "scripts/configure-nvme-sleep"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stub_bin = root / "bin"
            stub_bin.mkdir()
            _write_exe(stub_bin, "id", "echo 0\n")
            _write_exe(stub_bin, "update-initramfs", "exit 0\n")

            sys_root = root / "sys"
            etc_root = root / "etc"
            (etc_root / "modprobe.d").mkdir(parents=True)

            env = dict(os.environ)
            env["PATH"] = f"{stub_bin}:{env.get('PATH', '')}"
            env["SPARK_SYS_ROOT"] = str(sys_root)
            env["SPARK_ETC_ROOT"] = str(etc_root)

            # Missing prerequisite sysfs files must fail visibly naming the missing path.
            missing = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True)
            self.assertNotEqual(missing.returncode, 0)
            self.assertIn("apst_primary_timeout_ms", missing.stderr)

            params = sys_root / "module/nvme_core/parameters"
            params.mkdir(parents=True)
            (params / "apst_primary_timeout_ms").write_text("100\n", encoding="utf-8")
            (params / "apst_secondary_timeout_ms").write_text("1000\n", encoding="utf-8")
            qos = sys_root / "class/nvme/nvme0/power/pm_qos_latency_tolerance_us"
            qos.parent.mkdir(parents=True)
            qos.write_text("0\n", encoding="utf-8")

            # Use a negative-write guard via bash DEBUG? Instead verify final value is 0 and conf matches,
            # and verify zero latency never writes -1 by checking script exits cleanly on 0 and repeat runs.
            r1 = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True)
            self.assertEqual(r1.returncode, 0, r1.stderr)
            self.assertEqual(qos.read_text(encoding="utf-8").strip(), "0")
            conf = (etc_root / "modprobe.d/nvme-apst.conf").read_text(encoding="utf-8")
            self.assertEqual(
                conf.strip(),
                "options nvme_core apst_primary_timeout_ms=2000 apst_secondary_timeout_ms=60000",
            )

            # Repeat run must stay idempotent and never write negative numbers for t=0.
            trace = subprocess.run(["bash", "-x", str(script)], env=env, capture_output=True, text=True)
            self.assertEqual(trace.returncode, 0, trace.stderr)
            self.assertNotIn("echo -1", trace.stderr)
            self.assertEqual((etc_root / "modprobe.d/nvme-apst.conf").read_text(encoding="utf-8"), conf)

    def test_configure_swap_recovers_partial_swapfile_and_is_idempotent(self) -> None:
        script = ROOT / "scripts/configure-swap"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stub_bin = root / "bin"
            stub_bin.mkdir()
            prefix = root / "rootfs"
            (prefix / "etc/systemd/system").mkdir(parents=True)
            (prefix / "usr/local/sbin").mkdir(parents=True)
            (prefix / "proc").mkdir(parents=True)
            (prefix / "proc/swaps").write_text("Filename\tType\tSize\tUsed\tPriority\n", encoding="utf-8")
            fstab = prefix / "etc/fstab"
            fstab.write_text(
                "UUID=abc / ext4 defaults 0 1\n"
                "/swap.img none swap sw 0 0\n",
                encoding="utf-8",
            )
            # Partial /swap-64k.img left behind by an interrupted fallocate (no SWAPSPACE2 signature).
            swap_img = prefix / "swap-64k.img"
            swap_img.write_bytes(b"\x00" * 65536)

            mkswap_log = root / "mkswap.log"
            _write_exe(stub_bin, "id", "echo 0\n")
            _write_exe(stub_bin, "fallocate", """
                target="${!#}"
                python3 -c 'import sys; open(sys.argv[1], "wb").write(b"\\x00" * 65536)' "$target"
            """)
            _write_exe(stub_bin, "mkswap", f"""
                target="${{!#}}"
                echo "$target" >> {str(mkswap_log)!r}
                python3 -c '
import sys
with open(sys.argv[1], "r+b") as f:
    f.seek(65536 - 10)
    f.write(b"SWAPSPACE2")
' "$target"
            """)
            _write_exe(stub_bin, "systemctl", "exit 0\n")
            _write_exe(stub_bin, "systemd-analyze", "exit 0\n")

            env = dict(os.environ)
            env["PATH"] = f"{stub_bin}:{env.get('PATH', '')}"
            env["SPARK_ROOT_PREFIX"] = str(prefix)

            # First run must detect missing SWAPSPACE2 on the partial file and format it cleanly.
            r1 = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True)
            self.assertEqual(r1.returncode, 0, r1.stderr)
            self.assertEqual(len(mkswap_log.read_text(encoding="utf-8").splitlines()), 1)
            fstab_after_1 = fstab.read_text(encoding="utf-8")
            self.assertIn("/swap.img\tnone\tswap\tnoauto\t0\t0", fstab_after_1)

            # Second run must NOT reformat the valid swap file or duplicate noauto in fstab.
            r2 = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True)
            self.assertEqual(r2.returncode, 0, r2.stderr)
            self.assertEqual(len(mkswap_log.read_text(encoding="utf-8").splitlines()), 1)
            self.assertEqual(fstab.read_text(encoding="utf-8"), fstab_after_1)

    def test_lab_idle_start_rejects_http_error_pages_and_safely_quotes_log_name(self) -> None:
        script = ROOT / "scripts/lab_idle_start.sh"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stub_bin = root / "bin"
            stub_bin.mkdir()
            launched = root / "launched.log"
            curl_body = root / "metrics.body"
            curl_status = root / "curl.status"

            _write_exe(stub_bin, "curl", f"""
                code=$(cat {str(curl_status)!r})
                if [[ "$*" == *-f* && "$code" != "200" ]]; then
                  exit 22
                fi
                cat {str(curl_body)!r}
            """)
            _write_exe(stub_bin, "setsid", f"""
                echo "$*" >> {str(launched)!r}
                exit 0
            """)

            env = dict(os.environ)
            env["PATH"] = f"{stub_bin}:{env.get('PATH', '')}"
            env["HOME"] = str(root)
            env["SPARK_IDLE_SLEEP"] = "0"
            env["SPARK_LAUNCH_WAIT"] = "0"
            env["SPARK_IDLE_MAX_POLLS"] = "2"

            # 1) HTTP 500 error page (non-empty HTML, no vLLM metrics) must NOT trigger idle start.
            curl_status.write_text("500", encoding="utf-8")
            curl_body.write_text("<html>500 Internal Server Error</html>\n", encoding="utf-8")
            r_err = subprocess.run(["bash", str(script), "1", "test-run"], env=env, capture_output=True, text=True, timeout=5)
            self.assertEqual(r_err.returncode, 0, r_err.stderr)
            self.assertFalse(launched.exists(), "HTTP 500 error page triggered lab queue start")

            # 2) HTTP 200 without required vLLM metric names must NOT trigger idle start.
            curl_status.write_text("200", encoding="utf-8")
            curl_body.write_text("unrelated_metric 0\n", encoding="utf-8")
            r_missing = subprocess.run(["bash", str(script), "1", "test-run"], env=env, capture_output=True, text=True, timeout=5)
            self.assertEqual(r_missing.returncode, 0, r_missing.stderr)
            self.assertFalse(launched.exists(), "Missing vLLM metrics triggered lab queue start")

            # 3) Unsafe log_name with path traversal or shell metacharacters must be rejected.
            r_bad = subprocess.run(["bash", str(script), "1", "../bad;touch"], env=env, capture_output=True, text=True, timeout=5)
            self.assertNotEqual(r_bad.returncode, 0)

            # 4) Valid idle vLLM metrics trigger queue run cleanly on the second matching poll.
            curl_status.write_text("200", encoding="utf-8")
            curl_body.write_text(
                "vllm:num_requests_running 0\n"
                "vllm:num_requests_waiting 0\n"
                "vllm:request_success_total 7\n",
                encoding="utf-8",
            )
            r_ok = subprocess.run(["bash", str(script), "1", "clean-run"], env=env, capture_output=True, text=True, timeout=5)
            self.assertEqual(r_ok.returncode, 0, r_ok.stderr)
            self.assertTrue(launched.exists(), "Valid idle vLLM metrics did not trigger lab queue start")
            self.assertIn("clean-run", launched.read_text(encoding="utf-8"))

    def test_install_memory_saver_checks_prereqs_refreshes_dest_and_restores_uvm_on_failure(self) -> None:
        script = ROOT / "scripts/install-memory-saver"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1) Missing prerequisite tool (no dkms on minimal PATH) fails cleanly up front.
            minimal_bin = root / "minbin"
            minimal_bin.mkdir()
            for tool in ("bash", "python3", "dirname", "pwd"):
                found = subprocess.run(["which", tool], capture_output=True, text=True).stdout.strip()
                if found:
                    (minimal_bin / tool).symlink_to(found)
            env_min = {"PATH": str(minimal_bin), "HOME": str(root)}
            missing_res = subprocess.run(["bash", str(script)], env=env_min, capture_output=True, text=True)
            self.assertNotEqual(missing_res.returncode, 0)
            self.assertIn("dkms", missing_res.stderr)

            # 2) Disposable end-to-end run: pre-existing destination refreshes cleanly, and when
            #    dkms install fails after unloading nvidia_uvm, restoration is attempted and visible.
            stub_bin = root / "bin"
            stub_bin.mkdir()
            prefix = root / "rootfs"
            policy = json.loads((ROOT / "config/kernel-trial.json").read_text(encoding="utf-8"))
            saver = policy["memory_saver"]
            version = saver["version"]
            kernel = policy["candidate"]
            repo_url = saver["repository"]

            src_dir = root / "projects/dgx-spark-memory-saver"
            for sub in ("scripts", "patches", "packaging"):
                (src_dir / sub).mkdir(parents=True)
            _write_exe(src_dir / "scripts", "check", "exit 0\n")
            _write_exe(src_dir / "scripts", "status", 'echo "{}"\n')
            _write_exe(src_dir / "scripts", "driver-build", "exit 0\n")
            _write_exe(src_dir / "scripts", "refresh-initramfs", "exit 0\n")
            (src_dir / "scripts/driver_build.py").write_text("# stub\n", encoding="utf-8")
            (src_dir / "scripts/signing.py").write_text(
                "def check_pair(*a): pass\ndef require_enrolled(*a): pass\n",
                encoding="utf-8",
            )
            for fname in ("dkms.conf", "compatibility.json", "provenance.json", "provenance-610.json"):
                (src_dir / fname).write_text("{}\n", encoding="utf-8")
            (src_dir / "patches/0001-pack-user-leaf-tables.patch").write_text("", encoding="utf-8")
            (src_dir / "patches/0002-pack-user-leaf-tables-610.patch").write_text("", encoding="utf-8")
            (src_dir / "packaging/enable-packing.patch").write_text("", encoding="utf-8")

            # Pre-existing stale destination and loaded nvidia_uvm sysfs marker.
            stale_dest = prefix / f"usr/src/dgx-spark-memory-saver-{version}"
            stale_dest.mkdir(parents=True)
            (stale_dest / "stale").write_text("old", encoding="utf-8")
            (prefix / "sys/module/nvidia_uvm").mkdir(parents=True)

            modprobe_log = root / "modprobe.log"
            _write_exe(stub_bin, "sudo", 'exec "$@"\n')
            _write_exe(stub_bin, "docker", "exit 0\n")
            _write_exe(stub_bin, "git", f"""
                if [[ "$*" == *"remote get-url origin"* ]]; then
                  echo {repo_url!r}
                fi
                exit 0
            """)
            _write_exe(stub_bin, "mokutil", "exit 0\n")
            _write_exe(stub_bin, "uname", f'echo {kernel!r}\n')
            _write_exe(stub_bin, "fuser", "exit 1\n")
            _write_exe(stub_bin, "depmod", "exit 0\n")
            _write_exe(stub_bin, "update-initramfs", "exit 0\n")
            _write_exe(stub_bin, "dkms", """
                if [[ "$1" == "status" ]]; then
                  exit 0
                fi
                if [[ "$1" == "install" ]]; then
                  echo "simulated dkms install failure" >&2
                  exit 1
                fi
                exit 0
            """)
            _write_exe(stub_bin, "modprobe", f"""
                echo "$*" >> {str(modprobe_log)!r}
                if [[ "$1" == "-r" ]]; then
                  exit 0
                fi
                echo "simulated modprobe reload failure" >&2
                exit 1
            """)

            env = dict(os.environ)
            env["PATH"] = f"{stub_bin}:{env.get('PATH', '')}"
            env["HOME"] = str(root)
            env["SPARK_ROOT_PREFIX"] = str(prefix)

            res = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True)
            self.assertNotEqual(res.returncode, 0)
            self.assertFalse((stale_dest / "stale").exists(), "stale destination was not refreshed")
            self.assertEqual(
                modprobe_log.read_text(encoding="utf-8").splitlines(),
                ["-r nvidia_uvm", "nvidia_uvm"],
            )
            self.assertIn("failed to reload nvidia_uvm", res.stderr.lower())


if __name__ == "__main__":
    unittest.main()
