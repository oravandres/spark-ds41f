"""The independent watcher never runs recovery. Recovery is an explicit single operation."""
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spark_ds41f import model_watch as monitor
from spark_ds41f import model_recovery as recovery
from spark_ds41f import lab, cluster


class WatchTests(unittest.TestCase):
    def test_expected_model(self):
        for body, up in [(b'{"data":[{"id":"stock"}]}', True), (b'{"data":[{"id":"other"}]}', False),
                         (b"[]", False), (b"{}", False), (b"partial", False)]:
            with mock.patch.object(monitor.urllib.request, "urlopen", return_value=io.BytesIO(body)):
                self.assertEqual(monitor.failure("http://x", "stock", 1) is None, up)
        with mock.patch.object(monitor.urllib.request, "urlopen", side_effect=TimeoutError):
            self.assertEqual(monitor.failure("http://x", "stock", 1), "TimeoutError")

    def test_reset_trip_and_recovery(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(monitor.time, "sleep"), \
                mock.patch.object(monitor, "failure") as probe:
            state = Path(d) / "status.json"
            probe.side_effect = ["x", None, "x", "x", None]
            self.assertEqual(monitor.watch("x", "stock", 1, 1, 2, state, samples=5), 1)
            self.assertEqual(probe.call_count, 4)
            self.assertEqual(json.loads(state.read_text())["status"], "down")
            probe.side_effect = ["x", "x", None]
            self.assertEqual(monitor.watch("x", "stock", 1, 1, 2, state, samples=3, continuous=True), 0)
            self.assertEqual(json.loads(state.read_text())["status"], "up")

    def test_http_failure_omits_request_details(self):
        error = monitor.urllib.error.HTTPError("http://x/private", 503, "private", {}, None)
        with mock.patch.object(monitor.urllib.request, "urlopen", side_effect=error):
            self.assertEqual(monitor.failure("http://x", "stock", 1), "HTTP 503")


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for name in ("HOLD", "REQUEST", "LEGACY_HOLD", "LEGACY_REQUEST", "HOLD_LOCK"):
            self.patch(lab, name, Path(tmp.name) / name)
        self.node = dict(name="testhead", head=True, rank=0)
        self.nodes = dict(nodes=[self.node, dict(name="other", head=False, rank=1)])
        self.config = dict(container=dict(image="production", name="engine"))
        self.patch(lab, "production_configuration", mock.Mock(return_value=(self.config, self.nodes, {})))
        self.patch(lab, "published_problems", mock.Mock(return_value=[]))
        self.patch(cluster, "repository_dirty", mock.Mock(return_value=""))
        self.patch(cluster, "expected_command", mock.Mock(return_value=[]))
        self.patch(recovery.socket, "gethostname", mock.Mock(return_value="testhead"))
        self.remote = self.patch(cluster, "run_ssh", mock.Mock(return_value=mock.Mock(returncode=0)))
        self.patch(monitor, "failure", mock.Mock(return_value="offline"))
        self.item = dict(Id="old", State=dict(Status="exited", ExitCode=0, Running=False),
                         Config=dict(Image="production", Cmd=[],
                                     Labels={cluster.PROFILE_LABEL: cluster.DEFAULT_CLUSTER_CONFIG}))
        self.patch(recovery.subprocess, "check_output",
                   mock.Mock(side_effect=lambda *a, **k: json.dumps([self.item])))
        self.patch(lab, "production_live", mock.Mock(return_value=True))
        self.plan = ["live:    stopped: same image", "shape:   unchanged", "preflight: clean"]
        self.cli = self.patch(lab, "spark_cli", mock.Mock(side_effect=self.command))

    def patch(self, obj, key, value):
        patch = mock.patch.object(obj, key, value)
        self.addCleanup(patch.stop)
        return patch.start()

    def command(self, *args, capture=None):
        if capture is not None:
            capture.extend(self.plan)
        else:
            self.assertTrue(lab.HOLD.exists())
            self.assertEqual(args, ("--cluster-config", "config/cluster.json",
                                    "cluster", "start", "--replace", "--apply"))
        return 0

    def test_plan_and_explicit_recovery(self):
        recovery.recover()
        self.assertEqual(self.cli.call_count, 1)
        self.assertNotIn("--apply", self.cli.call_args.args)
        recovery.recover(True)
        self.assertEqual(self.cli.call_count, 3)
        self.assertFalse(lab.HOLD.exists())

    def test_blocked(self):
        for file in (lab.HOLD, lab.REQUEST, lab.LEGACY_REQUEST):
            file.write_text("{}")
            with self.assertRaises(RuntimeError):
                recovery.recover(True)
            file.unlink()
        self.remote.return_value.returncode = 1
        with self.assertRaises(RuntimeError):
            recovery.recover(True)
        self.remote.return_value.returncode = 0
        for field, value in [("ExitCode", 1), ("Running", True), ("OOMKilled", True)]:
            with mock.patch.dict(self.item["State"], {field: value}), self.assertRaises(RuntimeError):
                recovery.recover(True)
        with mock.patch.dict(self.item["Config"], Image="candidate"), self.assertRaises(RuntimeError):
            recovery.recover(True)
        with mock.patch.object(monitor, "failure", return_value=None), self.assertRaises(RuntimeError):
            recovery.recover(True)
        self.cli.assert_not_called()

    def test_identifies_mismatch_without_exposing_arguments(self):
        self.item["Config"].update(Image="private", Cmd=["--nnodes", "4", "private"])
        self.item["State"].update(ExitCode=137, OOMKilled=True)
        with self.assertRaises(RuntimeError) as error:
            recovery.recover(True)
        for field in ("exit=137", "oom=True", "image differs", "shape differs in nodes"):
            self.assertIn(field, str(error.exception))
        self.assertNotIn("private", str(error.exception))
        self.cli.assert_not_called()

    def test_unsafe_plan_and_failed_restore(self):
        self.plan[1] = "shape: CHANGES tp"
        with self.assertRaises(RuntimeError):
            recovery.recover(True)
        self.assertFalse(lab.HOLD.exists())
        self.plan[1] = "shape: unchanged"
        lab.production_live.return_value = False
        with self.assertRaises(RuntimeError):
            recovery.recover(True)
        self.assertTrue(lab.HOLD.exists())
        self.assertEqual(self.cli.call_count, 3)


class LeaderLivenessTests(unittest.TestCase):
    def test_detects_confirmed_leader_loss_leaving_orphan_workers(self):
        tracker = monitor.LaunchLivenessTracker(threshold=2)
        workers_l1 = {
            "dgx2": {"launch_id": "launch-1", "alive": True},
            "dgx3": {"launch_id": "launch-1", "alive": True},
        }
        up = tracker.observe(
            launch_id="launch-1",
            leader_alive=True,
            workers=workers_l1,
            api_error=None,
            requests_active=0,
        )
        self.assertEqual(up["classification"], "healthy_idle")
        self.assertFalse(up["confirmed_leader_loss"])
        self.assertEqual(up["orphan_workers"], [])

        first_loss = tracker.observe(
            launch_id="launch-1",
            leader_alive=False,
            workers=workers_l1,
            api_error="URLError (ConnectionRefusedError)",
            requests_active=None,
        )
        self.assertEqual(first_loss["classification"], "leader_lost_suspect")
        self.assertFalse(first_loss["confirmed_leader_loss"])
        self.assertEqual(first_loss["orphan_workers"], ["dgx2", "dgx3"])

        confirmed = tracker.observe(
            launch_id="launch-1",
            leader_alive=False,
            workers=workers_l1,
            api_error="URLError (ConnectionRefusedError)",
            requests_active=None,
        )
        self.assertEqual(confirmed["classification"], "orphaned_workers")
        self.assertTrue(confirmed["confirmed_leader_loss"])
        self.assertEqual(confirmed["orphan_workers"], ["dgx2", "dgx3"])
        self.assertEqual(confirmed["orphan_consecutive"], 2)

    def test_does_not_flag_healthy_idle_slow_prefill_unknown_or_clean_stop(self):
        tracker = monitor.LaunchLivenessTracker(threshold=2)
        workers = {"dgx2": {"launch_id": "launch-1", "alive": True}}

        # Healthy idle stays healthy_idle across repeated checks.
        for _ in range(3):
            ev = tracker.observe(
                launch_id="launch-1", leader_alive=True, workers=workers, api_error=None, requests_active=0
            )
            self.assertEqual(ev["classification"], "healthy_idle")
            self.assertFalse(ev["confirmed_leader_loss"])

        # Slow prefill: API times out while leader is confirmed alive and requests are in flight.
        for _ in range(5):
            ev = tracker.observe(
                launch_id="launch-1",
                leader_alive=True,
                workers=workers,
                api_error="TimeoutError",
                requests_active=2,
            )
            self.assertEqual(ev["classification"], "leader_busy_or_api_degraded")
            self.assertFalse(ev["confirmed_leader_loss"])
            self.assertEqual(ev["orphan_workers"], [])

        # Indeterminate leader probe (transient SSH/inspect failure) never confirms leader loss.
        for _ in range(3):
            ev = tracker.observe(
                launch_id="launch-1",
                leader_alive=None,
                workers=workers,
                api_error="TimeoutError",
                requests_active=None,
            )
            self.assertEqual(ev["classification"], "leader_unknown")
            self.assertFalse(ev["confirmed_leader_loss"])

        # Clean stop (leader and all workers exited) is stopped, not orphaned_workers.
        stopped = tracker.observe(
            launch_id="launch-1",
            leader_alive=False,
            workers={"dgx2": {"launch_id": "launch-1", "alive": False}},
            api_error="URLError (ConnectionRefusedError)",
            requests_active=None,
        )
        self.assertEqual(stopped["classification"], "stopped")
        self.assertFalse(stopped["confirmed_leader_loss"])
        self.assertEqual(stopped["orphan_workers"], [])

    def test_newly_replaced_launch_resets_state_and_ignores_late_old_signals(self):
        tracker = monitor.LaunchLivenessTracker(threshold=2)
        workers_l1 = {"dgx2": {"launch_id": "launch-1", "alive": True}}
        workers_l2 = {"dgx2": {"launch_id": "launch-2", "alive": True}}

        tracker.observe(
            launch_id="launch-1", leader_alive=True, workers=workers_l1, api_error=None, requests_active=0
        )
        # One suspect loss on launch-1, then cluster is replaced by launch-2.
        suspect = tracker.observe(
            launch_id="launch-1", leader_alive=False, workers=workers_l1, api_error="HTTP 503", requests_active=None
        )
        self.assertEqual(suspect["orphan_consecutive"], 1)

        replaced = tracker.observe(
            launch_id="launch-2", leader_alive=True, workers=workers_l2, api_error=None, requests_active=0
        )
        self.assertEqual(replaced["launch_id"], "launch-2")
        self.assertEqual(replaced["classification"], "healthy_idle")
        self.assertEqual(replaced["orphan_consecutive"], 0)
        self.assertFalse(replaced["confirmed_leader_loss"])

        # Late old signals from launch-1 claiming leader loss + live workers are ignored.
        for _ in range(3):
            late = tracker.observe(
                launch_id="launch-1",
                leader_alive=False,
                workers=workers_l1,
                api_error="TimeoutError",
                requests_active=None,
            )
            self.assertTrue(late["ignored_stale"])
            self.assertEqual(late["classification"], "stale_ignored")
            self.assertFalse(late["confirmed_leader_loss"])
            self.assertEqual(late["orphan_workers"], [])

        # Even if launch-2 later sees a worker tagged with launch-3, it is not counted as launch-2's orphan.
        mismatch = tracker.observe(
            launch_id="launch-2",
            leader_alive=False,
            workers={"dgx2": {"launch_id": "launch-3", "alive": True}},
            api_error="HTTP 503",
            requests_active=None,
            observed_seq=5,
        )
        self.assertEqual(mismatch["classification"], "stopped")
        self.assertEqual(mismatch["orphan_workers"], [])

        # Out-of-order delayed signal within the same launch is also ignored.
        out_of_order = tracker.observe(
            launch_id="launch-2",
            leader_alive=False,
            workers=workers_l2,
            api_error="TimeoutError",
            requests_active=None,
            observed_seq=3,
        )
        self.assertTrue(out_of_order["ignored_stale"])
        self.assertEqual(out_of_order["classification"], "stale_ignored")
        self.assertFalse(out_of_order["confirmed_leader_loss"])

    def test_watch_records_liveness_observations_without_invoking_recovery(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(monitor.time, "sleep"), \
                mock.patch.object(monitor, "failure", side_effect=["TimeoutError", "TimeoutError"]), \
                mock.patch.object(recovery, "recover", side_effect=AssertionError("watch must never recover")):
            state = Path(d) / "status.json"
            snapshots = iter([
                {
                    "launch_id": "launch-9",
                    "leader_alive": False,
                    "workers": {"dgx2": {"launch_id": "launch-9", "alive": True}},
                    "requests_active": None,
                },
                {
                    "launch_id": "launch-9",
                    "leader_alive": False,
                    "workers": {"dgx2": {"launch_id": "launch-9", "alive": True}},
                    "requests_active": None,
                },
            ])
            code = monitor.watch(
                "http://127.0.0.1:8000",
                "stock",
                1,
                1,
                2,
                state,
                samples=2,
                continuous=True,
                liveness_probe=lambda: next(snapshots),
            )
            self.assertEqual(code, 1)
            recorded = json.loads(state.read_text(encoding="utf-8"))
            self.assertEqual(recorded["liveness"]["classification"], "orphaned_workers")
            self.assertTrue(recorded["liveness"]["confirmed_leader_loss"])
            self.assertEqual(recorded["liveness"]["orphan_workers"], ["dgx2"])


if __name__ == "__main__":
    unittest.main()
