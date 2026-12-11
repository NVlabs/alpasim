# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Export a portable ASL review bundle or score an annotated bundle."""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from eval.scenario_rules.core import (
    EgoSample,
    Thresholds,
    artifact_sidecar,
    evaluate,
    load_annotations,
    make_report,
)


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


async def export_bundle(args: argparse.Namespace) -> None:
    destination = args.output
    destination.parent.mkdir(exist_ok=True, parents=True)
    if destination.exists():
        raise FileExistsError(destination)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        staged = Path(tmp) / "bundle"
        bundle = await _write_bundle(args, staged)
        staged.rename(destination)
    print(
        json.dumps(
            {
                "output": str(destination),
                "samples": len(bundle["samples"]),
                "frames": len(bundle["frames"]),
                "map_candidates": len(bundle["map_candidates"]),
            }
        )
    )


async def _write_bundle(args: argparse.Namespace, output: Path) -> dict:
    # Keep the score command usable with only Python and NumPy installed.
    from alpasim_utils.artifact import Artifact
    from alpasim_utils.types import scene_from_proto
    from google.protobuf.json_format import MessageToDict
    from PIL import Image
    from trajdata.maps.vec_map_elements import MapElementType

    from eval.asl_loader import load_scenario_eval_input_from_asl
    from eval.schema import EvalConfig, MetricVehicleConfig
    from eval.scorers.scenario_rules import trajectory_samples

    cfg = EvalConfig(
        parse_unstructured_debug_info=False,
        vehicle=MetricVehicleConfig(
            vehicle_shrink_factor=0, vehicle_corner_roundness=0
        ),
    )
    artifacts = Artifact.discover_from_glob(args.usdz_glob) if args.usdz_glob else {}
    scenario = await load_scenario_eval_input_from_asl(
        str(args.asl),
        cfg,
        artifacts,
        {"run_uuid": "scenario-rules", "run_name": "scenario-rules"},
    )
    scene = scene_from_proto(scenario.session_metadata.scene)
    if args.usdz_glob:
        artifact = artifacts[scene.source.source_id]
        if artifact.metadata.uuid != scene.source.usdz_uuid:
            raise ValueError("USDZ artifact version does not match rollout artifact_id")
    ego, dimensions = scenario.actor_trajectories["EGO"]
    intervals_s = [
        (int(b) - int(a)) / 1e6
        for a, b in zip(ego.timestamps_us[:-1], ego.timestamps_us[1:])
    ]
    bundle = {
        "schema_version": 1,
        "scene_key": scene.scene_key,
        "artifact_id": scene.source.usdz_uuid,
        "rollout_id": scenario.session_metadata.session_uuid,
        "coordinate_frame": "ASL local/world AABB-center poses; distances in meters; timestamps in microseconds",
        "ego_length_m": dimensions[0],
        "ego_width_m": dimensions[1],
        "first_driven_timestamp_us": (
            scenario.session_metadata.render_start_timestamp_us
            + scenario.force_gt_duration_us
            if scenario.force_gt_duration_us is not None
            else None
        ),
        "samples": [asdict(s) for s in trajectory_samples(ego)],
        "sample_intervals_s": {
            "min": min(intervals_s) if intervals_s else None,
            "median": statistics.median(intervals_s) if intervals_s else None,
            "max": max(intervals_s) if intervals_s else None,
        },
        "frames": [],
        "map_candidates": [],
        "map_available": scenario.vec_map is not None,
        "camera_calibrations": {},
    }
    if args.usdz_glob and scenario.vec_map is None:
        raise ValueError("Requested map was not found for the rollout scene")
    if scenario.vec_map is not None:
        for elem_type in (MapElementType.WAIT_LINE, MapElementType.TRAFFIC_SIGN):
            for element in scenario.vec_map.elements.get(elem_type, {}).values():
                if elem_type == MapElementType.WAIT_LINE:
                    candidate = {
                        "id": element.id,
                        "kind": "wait_line",
                        "type": element.wait_line_type,
                        "points": element.polyline.points.tolist(),
                    }
                else:
                    candidate = {
                        "id": element.id,
                        "kind": "traffic_sign",
                        "type": element.sign_type,
                        "position": element.position.tolist(),
                    }
                bundle["map_candidates"].append(candidate)
    if args.export_frames:
        import io

        if scenario.cameras is None:
            raise ValueError("ASL contains no camera frames")
        camera = scenario.cameras.camera_by_logical_id[args.camera_id]
        frame_dir = output / "frames"
        frame_dir.mkdir(parents=True, exist_ok=True)
        for ts, image_bytes in zip(
            camera.timestamps_us[:: args.every_n_frame],
            camera.images_bytes_list[:: args.every_n_frame],
            strict=True,
        ):
            with Image.open(io.BytesIO(image_bytes)) as image:
                width, height = image.size
                extension = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp"}.get(
                    image.format
                )
                relative_path = f"frames/{ts}.{extension or 'png'}"
                if extension:
                    (output / relative_path).write_bytes(image_bytes)
                else:
                    image.convert("RGB").save(output / relative_path, compress_level=1)
            bundle["frames"].append(
                {
                    "timestamp_us": ts,
                    "camera_id": args.camera_id,
                    "path": relative_path,
                    "width": width,
                    "height": height,
                }
            )
        for (
            camera_id,
            calibration,
        ) in scenario.cameras.calibrations_by_logical_id.items():
            bundle["camera_calibrations"][camera_id] = {
                "intrinsics": MessageToDict(
                    calibration.intrinsics, preserving_proto_field_name=True
                ),
                "rig_to_camera_matrix": calibration.rig_to_camera.as_se3().tolist(),
            }
    write_json(output / "bundle.json", bundle)
    write_json(
        output / "annotations.template.json",
        {
            "schema_version": 2,
            "scenes": {
                scene.scene_key: {"artifact_id": scene.source.usdz_uuid, "controls": []}
            },
        },
    )
    return bundle


def score_bundle_file(bundle_path, annotations_path, thresholds_path, output_path):
    inputs = [p for p in (bundle_path, annotations_path, thresholds_path) if p]
    bundle = json.loads(bundle_path.read_bytes())
    if annotations_path.is_dir():
        inputs.append(artifact_sidecar(annotations_path, bundle["artifact_id"]))
    if any(
        output_path.resolve() == p.resolve()
        or (output_path.exists() and p.exists() and output_path.samefile(p))
        for p in inputs
    ):
        raise ValueError("Output must be distinct from inputs")
    thresholds = Thresholds(
        **(json.loads(thresholds_path.read_text()) if thresholds_path else {})
    )
    return bundle, score(bundle, annotations_path, thresholds)


def score_bundle(args: argparse.Namespace) -> None:
    _, report = score_bundle_file(
        args.bundle, args.annotations, args.thresholds, args.output
    )
    write_json(args.output, report)
    print(
        json.dumps(
            {key: report[key] for key in ("crossings", "counts", "evaluated_fraction")}
        )
    )


def score(bundle, annotations_path, thresholds):
    if bundle["schema_version"] != 1:
        raise ValueError("Unsupported bundle schema_version")
    controls, regions = load_annotations(
        annotations_path,
        bundle["scene_key"],
        bundle["artifact_id"],
    )
    samples = [EgoSample(**sample) for sample in bundle["samples"]]
    events = evaluate(
        samples,
        bundle["ego_length_m"],
        controls,
        thresholds,
        bundle["first_driven_timestamp_us"],
    )
    report = make_report(events, controls, thresholds)
    if regions:
        from eval.scenario_rules.regions import classify_regions, summarize_keep_out

        if "ego_width_m" not in bundle:
            raise ValueError(
                "Region scoring requires ego_width_m; re-export the bundle"
            )
        report["region_samples"] = classify_regions(
            samples,
            bundle["ego_length_m"],
            bundle["ego_width_m"],
            regions,
            bundle["first_driven_timestamp_us"],
            thresholds.max_elevation_delta_m,
        )
        report["keep_out_summary"] = summarize_keep_out(report["region_samples"])
        report["scope"] = (
            "Annotated directed crossings and sampled construction regions during closed loop."
        )
    for event in report["events"]:
        event["evidence_frames"] = [
            frame
            for frame in bundle["frames"]
            if abs(frame["timestamp_us"] - event["timestamp_us"]) <= 1_000_000
        ]
    report.update(
        {key: bundle[key] for key in ("scene_key", "artifact_id", "rollout_id")}
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    export = sub.add_parser(
        "export", help="Extract actual ego poses and optional camera frames from ASL"
    )
    export.add_argument("--asl", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    export.add_argument("--usdz-glob", help="Optional exact-version USDZ map artifacts")
    export.add_argument("--export-frames", action="store_true")
    export.add_argument("--camera-id", default="camera_front_wide_120fov")
    export.add_argument("--every-n-frame", type=int, default=1)
    score = sub.add_parser("score", help="Evaluate an annotated portable bundle")
    score.add_argument("--bundle", type=Path, required=True)
    score.add_argument("--annotations", type=Path, required=True)
    score.add_argument(
        "--thresholds", type=Path, help="JSON object overriding rule thresholds"
    )
    score.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "export":
        if args.every_n_frame < 1:
            parser.error("--every-n-frame must be positive")
        if args.output.exists():
            parser.error("Export output directory must not already exist")
        asyncio.run(export_bundle(args))
    else:
        score_bundle(args)


if __name__ == "__main__":
    main()
