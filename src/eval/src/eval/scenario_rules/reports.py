# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Scenario rule evidence for individual rollouts and run aggregation."""

import hashlib
import json
import re
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

REPORT_NAME = "scenario_rule_report.json"


@contextmanager
def _report_file(path: Path):
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / "report.tmp"
        with temporary.open("w") as stream:
            yield stream
        temporary.replace(path)


def write_rollout_report(rollout_dir: Path, report: dict | None) -> None:
    path = rollout_dir / REPORT_NAME
    if report is None:
        path.unlink(missing_ok=True)
        return
    with _report_file(path) as output:
        json.dump(report, output, indent=2)
        output.write("\n")


def snapshot_digest(annotations: str) -> str:
    path = Path(annotations)
    # Wizard snapshots are content-addressed and mounted separately during aggregation.
    if path.parent.name == "scenario_rules" and re.fullmatch(
        r"[a-f0-9]{64}", path.name
    ):
        return path.name
    files = sorted(path.glob("*.json")) if path.is_dir() else [path]
    digest = hashlib.sha256()
    for file in files:
        digest.update(
            file.name.encode() + b"\0" + hashlib.sha256(file.read_bytes()).digest()
        )
    return digest.hexdigest()


def collect_rollout_reports(
    job_dirs: list[Path], aggregate_dir: Path, annotations_path: str | None
) -> dict:
    """Collect per-rollout evidence and count the coverage of the run."""
    destination = aggregate_dir / "scenario_rule_reports.jsonl"
    counts = {status: 0 for status in ("pass", "violation", "unknown")}
    summary = dict(
        enabled=annotations_path is not None,
        snapshot_sha256=None,
        matched_scenes=0,
        matched_rollouts=0,
        traffic_light_crossings=counts,
    )
    paths = sorted(
        path for job in job_dirs for path in (job / "rollouts").rglob(REPORT_NAME)
    )
    if not paths:
        destination.unlink(missing_ok=True)
        if annotations_path:
            summary["snapshot_sha256"] = snapshot_digest(annotations_path)
        return summary
    scenes = set()
    digests = set()
    with _report_file(destination) as output:
        for path in paths:
            with path.open() as source:
                report = json.load(source)
            scenes.add(report["scene_key"])
            if "snapshot_sha256" in report:
                digests.add(report["snapshot_sha256"])
            for event in report["events"]:
                if event["rule"] == "traffic_light":
                    counts[event["status"]] += 1
            json.dump(report, output)
            output.write("\n")
    if not digests and annotations_path:
        digests.add(snapshot_digest(annotations_path))
    if len(digests) == 1:
        summary["snapshot_sha256"] = next(iter(digests))
    elif digests:
        summary["snapshot_digests"] = sorted(digests)
    summary.update(
        enabled=True, matched_scenes=len(scenes), matched_rollouts=len(paths)
    )
    return summary
