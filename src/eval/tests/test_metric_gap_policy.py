# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

import math

import polars as pl
import pytest
from test_processing import unified_metrics_df  # noqa: F401

from eval.aggregation.processing import (
    UnprocessedMetricsDFs,
    aggregate_and_write_metrics_results_txt,
)
from eval.data import AggregationType, MetricReturn, create_metrics_dataframe


@pytest.mark.parametrize("legacy_first", [False, True])
@pytest.mark.parametrize("gap_in_warmup", [False, True])
def test_persisted_unknown_steps_exclude_only_their_rollouts(
    unified_metrics_df, tmp_path, legacy_first, gap_in_warmup  # noqa: F811
):
    """Parquet and mixed-era concatenation keep the policy per metric and rollout."""
    metric_frames = []
    expected = {}
    identities = (
        unified_metrics_df.select("scene_key", "rollout_id", "run_uuid", "run_name")
        .unique()
        .sort("run_uuid", "scene_key", "rollout_id")
    )
    for index, identity in enumerate(identities.iter_rows(named=True)):
        flagged = index % 3 != 1
        observed_event = index % 3 == 2
        values = [1.0 if observed_event else 0.0, 99.0 if flagged else 0.0, 0.0]
        valid = [True, False, True]
        if gap_in_warmup:
            values[0], values[1] = values[1], values[0]
            valid[0], valid[1] = valid[1], valid[0]
        metric = MetricReturn(
            name="custom_event",
            timestamps_us=[1000, 2000, 3000],
            values=values,
            valid=valid,
            time_aggregation=AggregationType.MAX,
            invalid_is_unknown=flagged,
        )
        metric_frames.append(create_metrics_dataframe([metric], **identity))
        key = (identity["run_uuid"], identity["scene_key"], identity["rollout_id"])
        if flagged and not gap_in_warmup:
            # The rollout's own verdict keeps an observed event; the aggregate
            # excludes the rollout whatever it observed.
            assert (
                (metric.aggregate() == 1.0)
                if observed_event
                else math.isnan(metric.aggregate())
            )
        else:
            expected[key] = 1.0 if observed_event else 0.0

    legacy = unified_metrics_df
    if gap_in_warmup:
        legacy = legacy.with_columns(
            pl.when(
                (pl.col("name") == "eval_relevant") & (pl.col("timestamps_us") == 1000)
            )
            .then(0.0)
            .otherwise(pl.col("values"))
            .alias("values")
        )
    legacy_dir, current_dir = tmp_path / "legacy", tmp_path / "current"
    legacy_dir.mkdir()
    current_dir.mkdir()
    UnprocessedMetricsDFs(legacy).save_to(legacy_dir)
    UnprocessedMetricsDFs(pl.concat(metric_frames)).save_to(current_dir)
    old = UnprocessedMetricsDFs.load_from(legacy_dir)
    new = UnprocessedMetricsDFs.load_from(current_dir)
    assert old.unprocessed_df.equals(legacy)
    combined = UnprocessedMetricsDFs.concat([old, new] if legacy_first else [new, old])
    result = aggregate_and_write_metrics_results_txt(
        combined.unprocessed_df, allow_aggregation_with_failed_rollouts=True
    )
    assert {
        (row["run_uuid"], row["scene_key"], row["rollout_id"]): row["custom_event"]
        for row in result.df_wide_avg_t.iter_rows(named=True)
    } == expected


@pytest.mark.parametrize("time_aggregation", AggregationType)
def test_steps_where_a_metric_does_not_apply_are_skipped(
    unified_metrics_df, time_aggregation  # noqa: F811
):
    """Offline aggregation reads the same valid steps as ``MetricReturn.aggregate``."""
    # End no scoring window early, so that every step below is aggregated.
    source = unified_metrics_df.filter(pl.col("run_uuid") == "uuid1").with_columns(
        pl.when(pl.col("name").str.contains("collision|offroad"))
        .then(0.0)
        .otherwise(pl.col("values"))
        .alias("values")
    )
    values_and_valid = {
        ("clip1@t0=AUTO", "rollout1"): ([math.inf, 3.0, 1.0], [False, True, True]),
        ("clip1@t0=AUTO", "rollout2"): ([3.0, math.nan, 1.0], [True, False, True]),
        ("clip2@t0=AUTO", "rollout1"): ([3.0, 1.0, math.inf], [True, True, False]),
        ("clip2@t0=AUTO", "rollout2"): ([math.inf] * 3, [False] * 3),
    }
    metric_frames = []
    expected = {}
    for (scene_key, rollout_id), (values, valid) in values_and_valid.items():
        metric = MetricReturn(
            name="custom_distance",
            timestamps_us=[1000, 2000, 3000],
            values=values,
            valid=valid,
            time_aggregation=time_aggregation,
        )
        metric_frames.append(
            create_metrics_dataframe(
                [metric], scene_key, rollout_id, "uuid1", "test_run_1"
            )
        )
        expected[scene_key, rollout_id] = metric.aggregate() if any(valid) else None

    result = aggregate_and_write_metrics_results_txt(
        pl.concat([source, *metric_frames], how="diagonal")
    )
    assert {
        (row["scene_key"], row["rollout_id"]): row["custom_distance"]
        for row in result.df_wide_avg_t.iter_rows(named=True)
    } == pytest.approx(expected)
    # Averaged over scenes, then over rollouts, without the never-valid rollout.
    first_rollout = (
        expected["clip1@t0=AUTO", "rollout1"] + expected["clip2@t0=AUTO", "rollout1"]
    ) / 2
    second_rollout = expected["clip1@t0=AUTO", "rollout2"]
    assert result.df_wide_avg_t_clip_rollout["custom_distance"].item() == pytest.approx(
        (first_rollout + second_rollout) / 2
    )
