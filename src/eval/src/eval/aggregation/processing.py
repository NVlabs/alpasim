# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 NVIDIA Corporation

import hashlib
import json
import logging
import math
import os
import pathlib
from collections import Counter
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import polars as pl
import seaborn as sns
import seaborn_polars as snl
from rich.console import Console
from rich.table import Table

from eval.aggregation.failed_rollouts import (
    FailedRollout,
    FailedRolloutInput,
    failed_rollout_summary_rows,
)
from eval.aggregation.modifiers import (
    AddCombinedEvent,
    MetricAggregationModifiers,
    RemoveTimestepsAfterEvent,
    RemoveTimestepsBeforeEvent,
    get_removed_rows,
)
from eval.aggregation.scene_score import score_rollout, validate_scene_score_config
from eval.data import AggregationType
from eval.online_map import SelectionReason
from eval.scenario_rules.core import STOP_SIGN_PENALTIES, TRAFFIC_LIGHT_PENALTIES
from eval.schema import SceneScoreConfig

logger = logging.getLogger(__name__)


def _normalize_invalid_is_unknown(df: pl.DataFrame) -> pl.DataFrame:
    """Read metrics recorded without ``invalid_is_unknown`` as skipping invalid steps."""
    if "invalid_is_unknown" not in df.columns:
        return df.with_columns(pl.lit(False).alias("invalid_is_unknown"))
    return df.with_columns(pl.col("invalid_is_unknown").fill_null(False))


DEFAULT_MODIFIERS = [
    RemoveTimestepsBeforeEvent(pl.col("eval_relevant") > 0.0),
    AddCombinedEvent(
        event=(pl.col("collision_any") > 0.0) | (pl.col("offroad") > 0.0),
        name="offroad_or_collision",
        time_aggregation="max",
    ),
    AddCombinedEvent(
        event=(pl.col("collision_front") > 0.0) | (pl.col("collision_lateral") > 0),
        name="collision_at_fault",
        time_aggregation="max",
    ),
    AddCombinedEvent(
        event=(pl.col("collision_at_fault") > 0.0) | (pl.col("offroad") > 0.0),
        name="offroad_or_collision_at_fault",
        time_aggregation="max",
    ),
    AddCombinedEvent(
        event=(
            pl.col("timestamps_us")
            - pl.col("timestamps_us").min().over("trajectory_uid")
        )
        / 20e6,
        name="duration_frac_20s",
        time_aggregation="last",
    ),
]

# These metrics describe the rendered rollout itself, including force-GT warmup,
# so trajectory/event modifiers must not discard their early frames.
FULL_ROLLOUT_METRICS = {"frame_quality_score"}


def gt_corridor_modifiers(
    max_dist_to_gt_trajectory: float,
) -> list[MetricAggregationModifiers]:
    """End each rollout's window once the ego is this far from the recorded drive."""
    return [
        RemoveTimestepsAfterEvent(
            pl.col("dist_to_gt_trajectory") >= max_dist_to_gt_trajectory
        )
    ]


def _add_progress_clipped_rel_metric(
    df_wide: pl.DataFrame,
    agg_function_df: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    if "progress_rel_to_total" not in df_wide.columns:
        return df_wide, agg_function_df
    if "progress_clipped_rel" in df_wide.columns:
        return df_wide, agg_function_df

    df_wide = df_wide.with_columns(
        pl.col("progress_rel_to_total").alias("progress_clipped_rel")
    )
    agg_function_df = pl.concat(
        [
            agg_function_df,
            pl.DataFrame(
                {"name": ["progress_clipped_rel"], "time_aggregation": ["last"]}
            ),
        ],
        how="vertical",
    )
    return df_wide, agg_function_df


def _combine_run_uuids_deterministically(run_uuids: pl.Series) -> str:
    normalized = [
        str(run_uuid) for run_uuid in run_uuids.drop_nulls().unique().sort().to_list()
    ]
    payload = "\x1f".join(normalized).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def add_rollout_and_trajectory_uids(
    df: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Add rollout and trajectory uids to the per_timestep_df.

    The rollout_uid (not to be confused with `rollout_id`!) is a unique id
    across scenes. So if `n_rollouts` was greater than one, we can use this
    to compute e.g. the std by treating each rollout as a separate simulation.

    The trajectory_uid is a unique id across scenes and runs. It's used for
    easier grouped computations in the internal processing of this script, but
    not needed by the end user.

    Returns:
        combined_per_timestep_df: The input dataframe with trajectory uids.
        trajectory_uid_df: A dataframe with the trajectory uids, rollout uids,
        and other metadata. Used to later join in the the rollout_uid and run
        name, after processing based on the trajectory_uid.
    """
    df = df.with_columns(
        # Different scenes share the same rollout_uid within a run.
        # Allows for computing the std across rollouts, averaging over clips.
        pl.concat_str(["run_uuid", "rollout_id"], separator="_").alias("rollout_uid"),
        # Unique even across scenes, i.e. truly unique per rollout.
        pl.concat_str(["run_uuid", "scene_key", "rollout_id"], separator="_").alias(
            "trajectory_uid"
        ),
    ).with_columns(
        pl.col("rollout_uid").rank("dense").over("scene_key").alias("rollout_uid"),
    )

    trajectory_uid_df = df.select(
        pl.col("trajectory_uid"),
        pl.col("rollout_uid"),
        pl.col("run_name"),
        pl.col("run_uuid"),
        pl.col("scene_key"),
        pl.col("rollout_id"),
    ).unique()

    df = df.drop(["run_name", "run_uuid", "scene_key", "rollout_id", "rollout_uid"])

    return df, trajectory_uid_df


def aggregate_over_clips(
    df_wide_avg_t: pl.DataFrame, trajectory_uid_df: pl.DataFrame
) -> pl.DataFrame:
    """Aggregate the metrics over clips.

    Note that we don't yet aggregate over "rollout_uids", allowing treating
    those as a separate simulation, hence allow to compute error bars.

    Args:
        df_wide_avg_t: The dataframe with the aggregated metrics over time.
        trajectory_uid_df: The dataframe with the trajectory uids.

    Returns:
        df_wide_avg_t_clip: The dataframe with the aggregated metrics over time
        and clips.
    """
    # Join "run_uuid" and "rollout_uid" back into the dataframe:
    df_wide_avg_t = df_wide_avg_t.join(
        trajectory_uid_df.select(
            pl.col("trajectory_uid"), pl.col("rollout_uid"), pl.col("run_uuid")
        ),
        on="trajectory_uid",
        how="left",
    ).drop("trajectory_uid")

    # Average over clips, `rollout_uid` is unique for each [run, batch, rollout]
    df_wide_avg_t_clip = df_wide_avg_t.group_by("run_uuid", "rollout_uid").agg(
        pl.col("*").mean(),
        pl.len().alias("n_clips"),
    )
    df_wide_avg_t_clip = df_wide_avg_t_clip.join(
        get_avg_dist_between_incidents(df_wide_avg_t),
        on=["run_uuid", "rollout_uid"],
        how="left",
    )
    return df_wide_avg_t_clip


def write_metrics_results_txt(
    df_wide_avg_t_clip_rollout: pl.DataFrame,
    agg_function_df: pl.DataFrame,
    output_path: str,
    modifiers: list[MetricAggregationModifiers] | None = None,
    warnings: list[str] | None = None,
) -> None:
    """Write the metrics results to a txt file.

    Args:
        df_wide_avg_t_clip_rollout: The dataframe with metrics aggregated over
            time,clips and rollouts, i.e. with one line per run.
        agg_function_df: The dataframe with the aggregation functions.
        output_path: The path to the output folder.
        warnings: Processing warnings to include in the output file.
    """
    console = Console(record=True, width=160)

    if warnings:
        console.rule("Warnings")
        counts = Counter(warnings)
        for msg, count in counts.items():
            suffix = f" (x{count})" if count > 1 else ""
            console.print(f"  [bold yellow]WARNING:[/bold yellow] {msg}{suffix}")

    if modifiers:
        console.rule("Modifiers applied:")
        for modifier in modifiers:
            console.print(modifier)

    console.rule("Results")

    column_names = df_wide_avg_t_clip_rollout.columns
    metric_names = [
        col
        for col in column_names
        if col not in ["run_name", "run_uuid", "n_rollouts", "n_clips"]
        and not col.endswith("_std")  # These are paired, each metric has a std.
    ]
    metric_names.sort()
    for row in df_wide_avg_t_clip_rollout.iter_rows(named=True):
        table = Table(
            title=f"Run: {row['run_name']}",
            caption=(
                f"n_clips: {row['n_clips']}, n_rollouts/clip: {row['n_rollouts']}\n"
                "Std deviation is over rollouts."
            ),
        )
        table.add_column("Metric Name", justify="left")
        table.add_column("Metric Value", justify="center")
        table.add_column("Time Aggregation", justify="center")
        for col_name in metric_names:
            val = row[col_name]
            agg_str = agg_function_df.filter(pl.col("name") == col_name)[
                "time_aggregation"
            ].to_list()
            agg_str = agg_str[0] if agg_str else None
            val_str = f"{val:.2f}" if val is not None else "N/A"
            table.add_row(
                col_name,
                (
                    f"{val_str} ± {row[f'{col_name}_std']:.2f}"
                    if row[f"{col_name}_std"] is not None
                    else val_str
                ),
                agg_str,
            )

        console.print(table)

    output_file = os.path.join(output_path, "metrics_results.txt")
    console.save_text(output_file)

    print(f"Results saved to {output_file}.")


def _json_safe(value: object) -> object:
    """Convert values from Polars rows into strict JSON-compatible values."""
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    return value


def write_results_summary_json(
    df_wide_avg_t: pl.DataFrame,
    df_wide_avg_t_clip_rollout: pl.DataFrame,
    output_path: str,
    failed_rollouts: list[FailedRolloutInput] | None = None,
    scene_score_config: SceneScoreConfig | None = None,
    scenario_rules_summary: dict | None = None,
) -> None:
    """Write per-rollout scoring results with run-level aggregate metrics."""
    scene_score_config = scene_score_config or SceneScoreConfig()
    scene_score_enabled = scene_score_config.enabled
    if scene_score_enabled:
        validate_scene_score_config(scene_score_config)

    metadata_columns = {"trajectory_uid", "rollout_uid"}
    rollout_rows = []
    sort_columns = [
        col
        for col in ["run_name", "run_uuid", "scene_key", "rollout_id"]
        if col in df_wide_avg_t.columns
    ]
    df_rollouts = df_wide_avg_t.sort(sort_columns) if sort_columns else df_wide_avg_t
    for row in df_rollouts.to_dicts():
        metrics = {k: v for k, v in row.items() if k not in metadata_columns}
        rollout_row = {
            "run_uuid": row.get("run_uuid"),
            "run_name": row.get("run_name"),
            "scene_key": row.get("scene_key"),
            "rollout_id": row.get("rollout_id"),
            "metrics": metrics,
        }
        if scene_score_enabled:
            score_result = score_rollout(
                row,
                scene_score_config,
            )
            passed = score_result.failure_reason is None
            rollout_row.update(
                {
                    "status": "pass" if passed else "fail",
                    "passed": passed,
                    "score": score_result.score,
                    "failure_reason": score_result.failure_reason,
                    "score_metrics": {
                        "progress_clipped_rel": row.get("progress_clipped_rel"),
                        "progress_rel": row.get("progress_rel"),
                        "progress_score": score_result.progress_score,
                        "scenario_rules_stop_sign_penalty": row.get(
                            "scenario_rules_stop_sign_penalty"
                        ),
                        "scenario_rules_traffic_light_penalty": row.get(
                            "scenario_rules_traffic_light_penalty"
                        ),
                        "scenario_rules_entry_prohibition_violation": row.get(
                            "scenario_rules_entry_prohibition_violation"
                        ),
                        "scenario_rules_keep_out_overlap_m2": row.get(
                            "scenario_rules_keep_out_overlap_m2"
                        ),
                        "collision_at_fault": row.get("collision_at_fault"),
                        "offroad": row.get("offroad"),
                        "dist_to_gt_trajectory": row.get("dist_to_gt_trajectory"),
                        "lateral_dist_to_gt_trajectory": row.get(
                            "lateral_dist_to_gt_trajectory"
                        ),
                        "left_corridor_laterally": row.get("left_corridor_laterally"),
                        "gt_dist_traveled_m": row.get("gt_dist_traveled_m"),
                    },
                }
            )
        else:
            rollout_row.update(
                {
                    "status": "unscored",
                    "passed": None,
                    "score": None,
                    "failure_reason": None,
                    "score_metrics": None,
                }
            )
        rollout_rows.append(rollout_row)

    failure_rows = failed_rollout_summary_rows(
        failed_rollouts,
        scene_score_enabled=scene_score_enabled,
    )
    rollout_rows.extend(failure_rows)

    payload = {
        "schema_version": 1,
        "scene_score_enabled": scene_score_enabled,
        "n_failed_rollouts": len(failure_rows),
        "rollouts": rollout_rows,
        "metrics_results": df_wide_avg_t_clip_rollout.to_dicts(),
    }
    if scenario_rules_summary is not None:
        payload["scenario_rules"] = scenario_rules_summary
    if scene_score_enabled:
        payload["score_criteria"] = {
            "progress_score": (
                f"min(clamp(progress_clipped_rel, 0, 1) / "
                f"{scene_score_config.progress_saturation_threshold}, 1.0)"
            ),
            "short_gt_distance_override": (
                "progress_score = 1.0 when gt_dist_traveled_m "
                f"< {scene_score_config.min_gt_distance_for_full_score_m}"
            ),
            "collision_at_fault": "== 0",
            "offroad": "== 0",
            "left_corridor_laterally": (
                "== 0 (lateral corridor exit fails; passing the end of the "
                "recording does not)"
            ),
        }
        rules_enabled = (
            scenario_rules_summary["enabled"]
            if scenario_rules_summary is not None
            else any(
                name.startswith("scenario_rules_") for name in df_wide_avg_t.columns
            )
        )
        if rules_enabled:
            payload["score_criteria"].update(
                {
                    "score": (
                        "0 on failure, otherwise progress_score * "
                        "(1 - max(scenario_rules_stop_sign_penalty, scenario_rules_traffic_light_penalty)). "
                        "An unevaluated penalty counts as 0."
                    ),
                    "scenario_rules_entry_prohibition_violation": "== 0 when a timed entry prohibition is evaluated",
                    "scenario_rules_keep_out_overlap_m2": "== 0 m² at every evaluated keep-out sample",
                }
            )
    output_file = os.path.join(output_path, "results-summary.json")
    with open(output_file, "w") as f:
        json.dump(_json_safe(payload), f, indent=2, sort_keys=True, allow_nan=False)


def rename_legend_handles(ax: plt.Axes, trajectory_uid_df: pl.DataFrame) -> None:
    """Rename the legend handles to the run names.

    Motivation: Run names aren't guaranteed to be unique. By doing the renaming
    only in the legend, and using run_uuids until then, we guarantee that
    nothing is meshed together by mistake.

    Args:
        ax: The axis to rename the legend handles for.
        trajectory_uid_df: The dataframe with the trajectory uids and run names.
    """
    run_uuid_to_name_dicts = (
        trajectory_uid_df.select(pl.col("run_uuid"), pl.col("run_name"))
        .unique()
        .to_dicts()
    )
    run_uuid_to_name = {d["run_uuid"]: d["run_name"] for d in run_uuid_to_name_dicts}

    # Get handles and labels
    handles, labels = ax.get_legend_handles_labels()

    # Apply mapping to create new labels
    new_labels = [run_uuid_to_name.get(label, label) for label in labels]

    # Create new legend
    ax.legend(handles=handles, labels=new_labels)


def plot_metrics_results(
    df_wide_avg_t_clip: pl.DataFrame,
    trajectory_uid_df: pl.DataFrame,
    output_path: str,
    errorbar: str = "ci",
) -> None:
    """Plot the metrics results.

    Args:
        df_wide_avg_t_clip: The dataframe with metrics aggregated over
            time and clips, NOT over rollouts (to allow for error bars).
        trajectory_uid_df: The dataframe with the trajectory uids and run names.
        output_path: The path to the output folder.
        errorbar: The type of error bar to plot.
    """
    sns.set_theme()
    df_long_avg = df_wide_avg_t_clip.drop("n_clips").unpivot(
        index=["run_uuid", "rollout_uid"],
    )

    # We do the renamin back to run_name last and only for plotting to not
    fig, ax = plt.subplots()

    snl.barplot(
        df_long_avg, x="variable", y="value", hue="run_uuid", errorbar=errorbar, ax=ax
    )
    plt.xticks(rotation=45, ha="right")
    rename_legend_handles(ax, trajectory_uid_df)
    ax.set_xlabel("")
    ax.set_ylabel("")
    output_file = os.path.join(output_path, "metrics_results.png")
    fig.savefig(output_file)
    print(f"Results plotted to {output_file}.")


@dataclass
class UnprocessedMetricsDFs:
    """Unprocessed metrics dataframe."""

    # Original metrics. Long format, unaggregated.
    unprocessed_df: pl.DataFrame

    def save_to(self, directory: pathlib.Path) -> None:
        self.unprocessed_df.write_parquet(directory / "metrics_unprocessed.parquet")

    @staticmethod
    def load_from(directory: pathlib.Path) -> "UnprocessedMetricsDFs":
        """Load the unprocessed metrics dataframe from a directory."""
        df = pl.read_parquet(directory / "metrics_unprocessed.parquet")

        # Backwards compatibility from when we weren't writing the
        # unprocessed df to parquet.
        if "run_name" not in df.columns:
            trajectory_uid_df = pl.read_parquet(directory / "trajectory_uid.parquet")
            df = df.join(
                trajectory_uid_df,
                on="trajectory_uid",
                how="left",
            ).drop("trajectory_uid", "rollout_uid")

        if "scene_key" not in df.columns:
            df = df.rename({"clipgt_id": "scene_key"}).with_columns(
                pl.concat_str([pl.col("scene_key"), pl.lit("@t0=AUTO")]).alias(
                    "scene_key"
                )
            )

        # Merge in: run_name, run_uuid, scene_key, rollout_id
        # return aggregate_and_write_metrics_results_txt(df)
        return UnprocessedMetricsDFs(df)

    @staticmethod
    def concat(
        pdfs: list["UnprocessedMetricsDFs"],
        rename_run_names: dict[str, str] | None = None,
    ) -> "UnprocessedMetricsDFs":
        """Concatenate a list of unprocessed metrics dataframes."""
        frames = [_normalize_invalid_is_unknown(pdf.unprocessed_df) for pdf in pdfs]
        columns = frames[0].columns
        metric_df = pl.concat([frame.select(columns) for frame in frames])
        if rename_run_names:
            metric_df = metric_df.with_columns(
                pl.col("run_name").replace(rename_run_names)
            )
        return UnprocessedMetricsDFs(metric_df)

    def process(
        self,
        force_same_run: bool = False,
        output_path: str | None = None,
        additional_modifiers: list[MetricAggregationModifiers] | None = None,
    ) -> "ProcessedMetricDFs":
        """Process the unprocessed metrics dataframe."""
        return aggregate_and_write_metrics_results_txt(
            self.unprocessed_df, force_same_run, output_path, additional_modifiers
        )

    def n_rollouts_simulated_per_clip(
        self, run_name: str | None = None, run_uuid: str | None = None
    ) -> int | pl.DataFrame:
        """Get the number of rollouts simulated per clip (before filtering).

        Args:
            run_name: The name of the run.
            run_uuid: The uuid of the run.

        Returns:
            The number of rollouts simulated per clip. If `run_name` or `run_uuid`
            is provided, or only a single run is present, returns the number of
            rollouts per clip for that run. Otherwise, returns a dataframe with
            `run_name`, `run_uuid`, and `n_rollouts`.
        """

        run_name_and_uuid_to_n_rollouts = (
            self.unprocessed_df.select(
                "run_uuid",
                "run_name",
                "scene_key",
                "rollout_id",
                "timestamps_us",
            )
            .unique()  # Remove duplicate metrics
            .group_by("run_uuid", "run_name", "scene_key", "timestamps_us")
            .agg(pl.col("rollout_id").count().alias("n_rollouts"))
            .select("run_uuid", "run_name", "n_rollouts")
            .unique()
            # .max()
        )
        if run_name is not None:
            return run_name_and_uuid_to_n_rollouts.filter(
                pl.col("run_name") == run_name
            )["n_rollouts"].item()
        if run_uuid is not None:
            return run_name_and_uuid_to_n_rollouts.filter(
                pl.col("run_uuid") == run_uuid
            )["n_rollouts"].item()
        if len(run_name_and_uuid_to_n_rollouts) == 1:
            return run_name_and_uuid_to_n_rollouts["n_rollouts"].item()
        return run_name_and_uuid_to_n_rollouts

    def __repr__(self) -> str:
        nr_trajectories = (
            self.unprocessed_df.select("run_uuid", "scene_key", "rollout_id")
            .unique()
            .shape[0]
        )
        return (
            f"{self.__class__.__name__}: \n"
            f"  Runs: {self.unprocessed_df['run_name'].unique().to_list()}\n"
            f"  Nr. Rows: {len(self.unprocessed_df)}\n"
            f"  Nr. Trajectories: {nr_trajectories}\n"
            f"  Nr. Rollouts per clip: {self.n_rollouts_simulated_per_clip()}\n"
            f"  Nr. Metrics: {len(self.unprocessed_df['name'].unique().to_list())}"
        )


@dataclass
class ProcessedMetricDFs(UnprocessedMetricsDFs):
    # Not aggregated yet, but with rollout and trajectory uids.
    df_long: pl.DataFrame
    df_wide: pl.DataFrame
    # Already modified - all further dfs are also modified!
    # Modifications are `_modifiers.MetricAggregationModifiers` applied in sequence.
    df_wide_modified: pl.DataFrame
    # Mapping of `trajectory_uid` to `run_uuid`, `run_name`, etc.
    trajectory_uid_df: pl.DataFrame
    # Wide format, aggregated over time.
    df_wide_avg_t: pl.DataFrame
    # Wide format, aggregated over time and clips.
    df_wide_avg_t_clip: pl.DataFrame
    # Wide format, aggregated over time, clips and rollouts (fully aggregated).
    df_wide_avg_t_clip_rollout: pl.DataFrame
    # Mapping of metric name to aggregation function used to aggregate over time.
    agg_function_df: pl.DataFrame
    # Combined run uuids. If `force_same_run` is True, the run uuids of the
    # individual array jobs are combined into a single run uuid.
    combined_run_uuids: str | None
    modifiers: list[MetricAggregationModifiers] | None
    # Warnings emitted during processing (e.g. missing columns filled with defaults).
    warnings: list[str] = field(default_factory=list)

    def __repr__(self) -> str:
        nr_trajectories = (
            self.df_wide_modified.select("trajectory_uid").unique().shape[0]
        )
        return (
            f"{self.__class__.__name__}: \n"
            f"  Runs: {self.unprocessed_df['run_name'].unique().to_list()}\n"
            f"  Nr. Trajectories: {nr_trajectories}\n"
            f"  Nr. Rollouts per clip: {self.n_rollouts_simulated_per_clip()}\n"
            f"  Nr. Metrics: {len(self.unprocessed_df['name'].unique().to_list())}"
            f"\n  Modifiers: {self.modifiers}"
        )

    def get_removed_rows(self) -> pl.DataFrame:
        """Get the rows that are removed by the modifiers."""
        df = get_removed_rows(self.df_wide, self.df_wide_modified)
        return df.join(self.trajectory_uid_df, on="trajectory_uid", how="left").drop(
            ["trajectory_uid", "rollout_uid"]
        )

    def get_removed_trajectories(self) -> pl.DataFrame:
        """Get the trajectories that are removed by the modifiers.

        Returns:
            df with `run_uuid`, `run_name`, `scene_key`, `rollout_id` of the
            trajectories that are removed by the modifiers.
        """
        touched_trajectories = (
            self.get_removed_rows()
            .select(["run_uuid", "run_name", "scene_key", "rollout_id"])
            .unique()
        )
        # Remove the ones that are still in the df_wide_avg_t
        return touched_trajectories.join(
            self.df_wide_avg_t,
            on=["run_uuid", "run_name", "scene_key", "rollout_id"],
            how="anti",
        )

    def get_rollouts_per_clip(
        self, run_name: str | None = None, run_uuid: str | None = None
    ) -> pl.DataFrame:
        """Get the number of rollouts per clip.

        Args:
            run_name: The name of the run.
            run_uuid: The uuid of the run.

        Returns:
            A dataframe with the number of rollouts per clip. If `run_name` or
            `run_uuid` is provided, returns the number of rollouts per clip for
            that run. Otherwise, returns a dataframe with `run_name`, `run_uuid`,
            and `n_rollouts`.
        """

        def _get_n_rollouts_per_clip(df: pl.DataFrame) -> pl.DataFrame:
            """Returns df with `run_uuid`, `run_name`, `scene_key`, and `n_rollouts`."""
            return (
                df.select("run_uuid", "run_name", "scene_key", "rollout_id")
                .unique()
                .group_by("run_uuid", "run_name", "scene_key")
                .agg(pl.col("rollout_id").count().alias("n_rollouts"))
            )

        # Assign 0 rollouts to the removed trajectories. This is only true for those
        # that do not appear at all in the df_wide_avg_t.
        removed_trajectories = _get_n_rollouts_per_clip(
            self.get_removed_trajectories()
        ).with_columns(pl.lit(0).alias("n_rollouts"))
        remaining_trajectories = _get_n_rollouts_per_clip(self.df_wide_avg_t)
        df = pl.concat(
            [
                remaining_trajectories,
                removed_trajectories.join(  # Only concat those not in `remaining_trajectories`
                    remaining_trajectories,
                    on=["run_uuid", "run_name", "scene_key"],
                    how="anti",
                ),
            ],
            how="vertical_relaxed",
        )
        if run_name is not None:
            return df.filter(pl.col("run_name") == run_name)
        if run_uuid is not None:
            return df.filter(pl.col("run_uuid") == run_uuid)
        return df


def _rule_failure(frame: pl.DataFrame) -> pl.Expr:
    conditions = [
        pl.col(key).fill_null(0) > 0
        for key in (
            "scenario_rules_entry_prohibition_violation",
            "scenario_rules_keep_out_overlap_m2",
        )
        if key in frame.columns
    ]
    for key, threshold in (
        ("scenario_rules_stop_sign_penalty", STOP_SIGN_PENALTIES["DID_NOT_STOP"]),
        (
            "scenario_rules_traffic_light_penalty",
            TRAFFIC_LIGHT_PENALTIES["ROLLING_STOP"],
        ),
    ):
        if key in frame.columns:
            conditions.append(pl.col(key).fill_null(0) >= threshold)
    return pl.any_horizontal(conditions) if conditions else pl.lit(False)


def get_avg_dist_between_incidents(df_wide_avg_t: pl.DataFrame) -> pl.DataFrame:
    """Computes Kms Per Incident."""

    rule_failure = _rule_failure(df_wide_avg_t)
    at_fault = pl.max_horizontal("offroad_or_collision_at_fault", rule_failure)
    incident = pl.max_horizontal("offroad_or_collision", rule_failure)
    df = df_wide_avg_t.group_by(["run_uuid", "rollout_uid"]).agg(
        pl.col("dist_traveled_m").sum().alias("sum_dist_traveled_m"),
        incident.sum().alias("sum_incidents"),
        at_fault.sum().alias("sum_incidents_at_fault"),
    )

    return df.with_columns(
        (pl.col("sum_dist_traveled_m") / pl.col("sum_incidents") / 1000).alias(
            "avg_dist_between_incidents"
        ),
        (pl.col("sum_dist_traveled_m") / pl.col("sum_incidents_at_fault") / 1000).alias(
            "avg_dist_between_incidents_at_fault"
        ),
    ).drop(
        "sum_dist_traveled_m",
        "sum_incidents",
        "sum_incidents_at_fault",
    )


def aggregate_and_write_metrics_results_txt(
    metrics_df: pl.DataFrame,
    force_same_run: bool = False,
    output_path: str | None = None,
    additional_modifiers: list[MetricAggregationModifiers] | None = None,
    failed_rollouts: list[FailedRolloutInput] | None = None,
    scene_score_config: SceneScoreConfig | None = None,
    allow_aggregation_with_failed_rollouts: bool = False,
    scenario_rules_summary: dict | None = None,
) -> ProcessedMetricDFs:
    """
    Evaluate the eval parquet file.

    Args:
        eval_df: The eval parquet file. Expected columns:
            timestamps_us[int]: The timestamps of the metric.
            value[float]: The value of the metric at that timestamp.
            valid[bool]: Whether the metric is valid at that timestamp.
            metric_name[str]: The name of the metric.
            scene_key[str]: Canonical source-and-time scene identity.
            rollout_id[str]: The rollout id of the rollout.
            run_uuid[str]: The run uuid of the simulation run (unique).
            run_name[str]: The name of the simulation run (not necessarily unique).
            time_aggregation[str]: How the metric should be aggregated over
            time.
        force_same_run: If True, the metrics will be aggregated over different
            run-uuids. This is useful for aggregating array jobs. Note that this
            requires that scene keys are unique across different run UUIDs.
        output_path: The path to the output folder. Writes the metrics results to
            a txt file and a png file. If None, no outputs are written.
    """

    processing_warnings: list[str] = []

    combined_run_uuids = None
    if force_same_run:
        # Combine the run_uuids of the individual array jobs.
        combined_run_uuids = _combine_run_uuids_deterministically(
            metrics_df["run_uuid"]
        )
        metrics_df = metrics_df.with_columns(
            pl.lit(combined_run_uuids).alias("run_uuid")
        )

    metrics_df = _normalize_invalid_is_unknown(metrics_df)
    df_long, trajectory_uid_df = add_rollout_and_trajectory_uids(metrics_df)

    # An unknown step has no value, so modifiers cannot read an event into it.
    df_long = df_long.with_columns(
        pl.when(
            (
                pl.col("invalid_is_unknown")
                | pl.col("name").is_in(
                    [
                        "scenario_rules_stop_sign_violation_any",
                        "scenario_rules_traffic_light_violation_any",
                    ]
                )
            )
            & ~pl.col("valid")
        )
        .then(None)
        .otherwise(pl.col("values"))
        .alias("values")
    )

    agg_function_df = df_long.group_by("name").agg(
        pl.col("time_aggregation").first().alias("time_aggregation"),
    )

    # Convert to wide format - easier for some computations. Sorting is important.
    df_wide = df_long.pivot(
        values="values",
        index=["trajectory_uid", "timestamps_us"],
        on="name",
    ).sort(["trajectory_uid", "timestamps_us"])

    # When no map is loaded, offroad is not computed. Add a default so modifiers that
    # reference it (e.g. offroad_or_collision) do not fail.
    if "offroad" not in df_wide.columns:
        df_wide = df_wide.with_columns(pl.lit(0.0).alias("offroad"))
        msg = (
            "No offroad column found in the metrics dataframe. "
            "Adding a default value of 0.0."
        )
        logger.warning(msg)
        processing_warnings.append(msg)

    df_wide_modified = df_wide
    # An online map covers the time from its first to its last snapshot, and a rollout
    # can start a little earlier or run a few steps longer. Those steps are outside
    # the scoring window, like warmup: the drive has no unknown outcome there.
    if "online_map_selection_reason" in df_wide.columns:
        df_wide_modified = df_wide.filter(
            pl.col("online_map_selection_reason").ne_missing(
                float(SelectionReason.TIME)
            )
        )
    incident_cutoff = RemoveTimestepsAfterEvent(
        (pl.col("offroad_or_collision") > 0) | _rule_failure(df_wide)
    )
    additional_modifiers = [
        *DEFAULT_MODIFIERS,
        incident_cutoff,
        *(additional_modifiers or []),
    ]
    for modifier in additional_modifiers:
        df_wide_modified, agg_function_df = modifier(df_wide_modified, agg_function_df)
    df_wide_modified, agg_function_df = _add_progress_clipped_rel_metric(
        df_wide_modified,
        agg_function_df,
    )

    # An unknown step that survives the filtering above leaves its rollout
    # without a determinate outcome. Exclude such rollouts whole, whatever they observed,
    # so aggregates do not depend on which outcomes were observable, and report them as
    # failed rollouts. The frame tables keep them for diagnostics and video rendering.
    selection_reasons = df_long.filter(
        pl.col("name") == "online_map_selection_reason"
    ).select("trajectory_uid", "timestamps_us", pl.col("values").alias("reason"))
    unknown_steps = (
        df_long.filter(pl.col("invalid_is_unknown") & ~pl.col("valid"))
        .join(
            df_wide_modified.select("trajectory_uid", "timestamps_us"),
            on=["trajectory_uid", "timestamps_us"],
            how="semi",
        )
        .join(selection_reasons, on=["trajectory_uid", "timestamps_us"], how="left")
        .join(trajectory_uid_df, on="trajectory_uid", validate="m:1")
    )
    unknown_rollouts = []
    if unknown_steps.height:
        for steps in unknown_steps.partition_by("trajectory_uid"):
            identity = steps.row(0, named=True)
            error = (
                f"Unknown {', '.join(sorted(set(steps['name'])))}; "
                f"unobserved timesteps: {steps['timestamps_us'].n_unique()}"
            )
            reasons = {
                SelectionReason(int(v)).name for v in steps["reason"].drop_nulls()
            }
            if reasons:
                error += f"; online-map selection: {', '.join(sorted(reasons))}"
            unknown_rollouts.append(
                FailedRollout(
                    run_name=identity["run_name"],
                    run_uuid=identity["run_uuid"],
                    scene_key=identity["scene_key"],
                    rollout_id=identity["rollout_id"],
                    error=error,
                )
            )
        df_wide_modified = df_wide_modified.join(
            unknown_steps.select("trajectory_uid").unique(),
            on="trajectory_uid",
            how="anti",
        )
        msg = f"Excluded {len(unknown_rollouts)} rollouts with unknown metric outcomes"
        logger.warning(msg)
        processing_warnings.append(msg)

    full_rollout_agg_function_df = agg_function_df.filter(
        pl.col("name").is_in(FULL_ROLLOUT_METRICS)
    )
    modified_agg_function_df = agg_function_df.filter(
        ~pl.col("name").is_in(FULL_ROLLOUT_METRICS)
    )

    # Aggregate over time. Full-rollout image metrics use the unmodified frame
    # table; driving metrics retain the normal pre/post-event modifiers.
    df_wide_avg_t = df_wide_modified.group_by(["trajectory_uid"]).agg(
        *[
            AggregationType(row["time_aggregation"]).get_polars_agg_expr(row["name"])
            for row in modified_agg_function_df.iter_rows(named=True)
        ]
    )

    if len(full_rollout_agg_function_df) > 0:
        full_rollout_avg_t = df_wide.group_by(["trajectory_uid"]).agg(
            *[
                AggregationType(row["time_aggregation"]).get_polars_agg_expr(
                    row["name"]
                )
                for row in full_rollout_agg_function_df.iter_rows(named=True)
            ]
        )
        df_wide_avg_t = df_wide_avg_t.join(
            full_rollout_avg_t,
            on="trajectory_uid",
            how="left",
            validate="1:1",
        )

    # Also adds "KPI" and "KPI_at_fault" to the df_wide_avg_t
    df_wide_avg_t_clip = aggregate_over_clips(df_wide_avg_t, trajectory_uid_df)

    # Average over rollouts -> One line per run
    df_wide_avg_t_clip_rollout = (
        df_wide_avg_t_clip.drop("rollout_uid")
        .group_by("run_uuid")
        .agg(
            pl.col("*").mean(),
            pl.col("*").std().name.suffix("_std"),
            pl.len().alias("n_rollouts"),
        )
    )

    # Join back the run_name for easier interpretation of results
    df_wide_avg_t_clip_rollout = df_wide_avg_t_clip_rollout.join(
        trajectory_uid_df.select(pl.col("run_uuid"), pl.col("run_name")).unique(),
        on="run_uuid",
        how="left",
    )

    df_wide_avg_t = df_wide_avg_t.join(
        trajectory_uid_df.select(
            [
                "trajectory_uid",
                "rollout_uid",
                "run_name",
                "run_uuid",
                "scene_key",
                "rollout_id",
            ]
        ).unique(),
        on="trajectory_uid",
        how="left",
    )

    if output_path:
        write_metrics_results_txt(
            df_wide_avg_t_clip_rollout,
            agg_function_df,
            output_path,
            additional_modifiers,
            processing_warnings,
        )
        df_wide_avg_t_clip_rollout.write_parquet(
            pathlib.Path(output_path) / "metrics_results.parquet"
        )
        write_results_summary_json(
            df_wide_avg_t,
            df_wide_avg_t_clip_rollout,
            output_path,
            failed_rollouts=[*(failed_rollouts or []), *unknown_rollouts],
            scene_score_config=scene_score_config,
            scenario_rules_summary=scenario_rules_summary,
        )
        if not df_wide_avg_t_clip.is_empty():
            plot_metrics_results(df_wide_avg_t_clip, trajectory_uid_df, output_path)

    if unknown_rollouts and not allow_aggregation_with_failed_rollouts:
        raise ValueError(
            f"{len(unknown_rollouts)} rollouts have unknown metric outcomes; "
            "set eval.allow_aggregation_with_failed_rollouts=true to aggregate the remaining rollouts. "
            "Failure details are retained in results-summary.json when output_path is set."
        )

    return ProcessedMetricDFs(
        unprocessed_df=metrics_df,
        df_long=df_long,
        df_wide=df_wide,
        df_wide_modified=df_wide_modified,
        trajectory_uid_df=trajectory_uid_df,
        df_wide_avg_t=df_wide_avg_t,
        df_wide_avg_t_clip=df_wide_avg_t_clip,
        df_wide_avg_t_clip_rollout=df_wide_avg_t_clip_rollout,
        agg_function_df=agg_function_df,
        combined_run_uuids=combined_run_uuids,
        modifiers=additional_modifiers,
        warnings=processing_warnings,
    )
