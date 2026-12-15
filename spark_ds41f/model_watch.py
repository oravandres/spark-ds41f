"""Poll the serving API independently of the engine and its exit status."""
from __future__ import annotations

import argparse
import datetime as dt
import http.client
import json
import os
from pathlib import Path
import tempfile
import time
import urllib.error
import urllib.request


def failure(url: str, model: str, timeout: float) -> str | None:
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/v1/models", timeout=timeout) as response:
            result = json.loads(response.read(1024 * 1024))
        rows = result.get("data") if isinstance(result, dict) else None
        if not isinstance(rows, list):
            return "invalid model list"
        if not any(
            isinstance(row, dict) and row.get("id") == model for row in rows
        ):
            return "expected model absent"
    except urllib.error.HTTPError as exc:
        return f"HTTP {exc.code}"
    except urllib.error.URLError as exc:
        return f"URLError ({type(exc.reason).__name__})"
    except (OSError, ValueError, http.client.HTTPException) as exc:
        return type(exc).__name__
    return None


def record(path: Path, event: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as handle:
        json.dump(event, handle)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.replace(handle.name, path)
    finally:
        Path(handle.name).unlink(missing_ok=True)


class LaunchLivenessTracker:
    """Observation-only tracker separating leader identity, worker liveness, and API state.

    Detects confirmed leader loss leaving live workers from the same launch while
    ignoring late signals from retired launches or stale sequence numbers, and never
    treating healthy idle, slow-prefill API slowdowns, unknown probes, or clean stops
    as orphaned workers.
    """

    def __init__(self, threshold: int = 3) -> None:
        if threshold < 1:
            raise ValueError("threshold must be positive")
        self.threshold = threshold
        self.current_launch_id: str | None = None
        self.retired_launches: set[str] = set()
        self.orphan_consecutive: int = 0
        self._last_seq: dict[str, int] = {}

    def observe(
        self,
        *,
        launch_id: str,
        leader_alive: bool | None,
        workers: dict[str, dict],
        api_error: str | None,
        requests_active: int | None = None,
        observed_seq: int | None = None,
    ) -> dict:
        leader_state = "alive" if leader_alive is True else "dead" if leader_alive is False else "unknown"
        api_state = "up" if api_error is None else "error"

        if launch_id in self.retired_launches or (
            observed_seq is not None and observed_seq <= self._last_seq.get(launch_id, -1)
        ):
            return {
                "launch_id": self.current_launch_id or launch_id,
                "signal_launch_id": launch_id,
                "leader_state": leader_state,
                "api_state": api_state,
                "api_reason": api_error,
                "requests_active": requests_active,
                "orphan_workers": [],
                "orphan_consecutive": self.orphan_consecutive,
                "classification": "stale_ignored",
                "confirmed_leader_loss": False,
                "ignored_stale": True,
            }

        if self.current_launch_id is None:
            self.current_launch_id = launch_id
        elif launch_id != self.current_launch_id:
            if leader_alive is True:
                self.retired_launches.add(self.current_launch_id)
                self.current_launch_id = launch_id
                self.orphan_consecutive = 0
            else:
                return {
                    "launch_id": self.current_launch_id,
                    "signal_launch_id": launch_id,
                    "leader_state": leader_state,
                    "api_state": api_state,
                    "api_reason": api_error,
                    "requests_active": requests_active,
                    "orphan_workers": [],
                    "orphan_consecutive": self.orphan_consecutive,
                    "classification": "stale_ignored",
                    "confirmed_leader_loss": False,
                    "ignored_stale": True,
                }

        if observed_seq is not None:
            self._last_seq[launch_id] = observed_seq

        live_workers = sorted(
            name
            for name, info in workers.items()
            if isinstance(info, dict) and info.get("alive") and info.get("launch_id") == self.current_launch_id
        )

        if leader_alive is True:
            self.orphan_consecutive = 0
            if api_error is not None:
                classification = "leader_busy_or_api_degraded"
            elif (requests_active or 0) > 0:
                classification = "healthy_busy"
            else:
                classification = "healthy_idle"
            orphan_workers: list[str] = []
        elif leader_alive is None:
            classification = "leader_unknown"
            orphan_workers = []
        elif live_workers:
            self.orphan_consecutive += 1
            classification = (
                "orphaned_workers"
                if self.orphan_consecutive >= self.threshold
                else "leader_lost_suspect"
            )
            orphan_workers = live_workers
        else:
            self.orphan_consecutive = 0
            classification = "stopped"
            orphan_workers = []

        return {
            "launch_id": self.current_launch_id,
            "leader_state": leader_state,
            "api_state": api_state,
            "api_reason": api_error,
            "requests_active": requests_active,
            "orphan_workers": orphan_workers,
            "orphan_consecutive": self.orphan_consecutive,
            "classification": classification,
            "confirmed_leader_loss": classification == "orphaned_workers",
            "ignored_stale": False,
        }


def watch(
    url,
    model,
    timeout,
    interval,
    threshold,
    state,
    *,
    samples=0,
    continuous=False,
    liveness_probe=None,
):
    consecutive = 0
    last = None
    count = 0
    tracker = LaunchLivenessTracker(threshold=threshold) if liveness_probe is not None else None
    while True:
        error = failure(url, model, timeout)
        consecutive = consecutive + 1 if error else 0
        count += 1
        status = "down" if consecutive >= threshold else "suspect" if error else "up"
        event = dict(at=dt.datetime.now(dt.timezone.utc).isoformat(), status=status,
                     model=model, consecutive=consecutive, reason=error,
                     sample=count, threshold=threshold, timeout_seconds=timeout)
        liveness_class = None
        if tracker is not None:
            snap = liveness_probe()
            liveness = tracker.observe(
                launch_id=snap["launch_id"],
                leader_alive=snap.get("leader_alive"),
                workers=snap.get("workers") or {},
                api_error=error,
                requests_active=snap.get("requests_active"),
                observed_seq=snap.get("observed_seq"),
            )
            event["liveness"] = liveness
            liveness_class = liveness["classification"]
        if state is not None:
            record(state, event)
        marker = status if liveness_class is None else (status, liveness_class)
        if marker != last:
            print(json.dumps(event), flush=True)
            last = marker
        if status == "down" and not continuous:
            return 1
        if samples and count >= samples:
            return int(error is not None)
        time.sleep(interval)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="deepseek-v4.1-flash")
    parser.add_argument("--timeout", type=float, default=5)
    parser.add_argument("--interval", type=float, default=10)
    parser.add_argument("--threshold", type=int, default=3)
    parser.add_argument("--samples", type=int, default=0, help="zero means unlimited")
    parser.add_argument("--continuous", action="store_true", help="keep checking through outages")
    parser.add_argument("--state", type=Path)
    args = parser.parse_args()
    if min(args.timeout, args.interval, args.threshold) <= 0 or args.samples < 0:
        parser.error("timeouts, interval and threshold must be positive, samples nonnegative")
    return watch(**vars(args))


if __name__ == "__main__":
    raise SystemExit(main())
