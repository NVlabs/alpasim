## Evaluation

> :warning: This codebase is new and not yet battle-tested. Metrics can often
> have weird corner-cases. If you encounter one, please let us know.
> The generated videos show all computed metric, including per-timestamp
> result, making it easy to check if metric results look reasonable.

This module is a refactored version of the `KPI` service. It
* Reads in ASL logs
* Computes metrics (see [`src/eval/scorers/__init__.py`](src/eval/scorers/__init__.py) for list of
  implemented "Scorers")
* Saves results locally as parquet files
* And generates a video (see image) - stored locally.

### Configuration

See [schema.py](src/eval/schema.py). Video output is controlled by `eval.video`: use `video_layouts` to select which layouts to render (e.g. `DEFAULT`, `REASONING_OVERLAY`) and `reasoning_text_refresh_interval_s` for the reasoning overlay layout.

## Writing your own metric scorer

A key motivation for this module was to make writing new scorers fast and easy.
To do so, we:
* Rely heavily on dataclasses for storing the information parsed from ASL. The
  information is organised hierarchically, with the root being `SimulationResult` in
  [`data.py`](src/eval/data.py). Use `ScenarioEvaluator` for evaluation and
  `asl_loader.load_scenario_eval_input_from_asl()` to load ASL files.
* We don't use indexing by index, but always by timestamp_us, to reduce
  off-by-one errors.
* We rely on the `Trajectory` class from AlpaSim, which allows indexing into
  trajectories by timestamp. We expand this class to `RenderableTrajectory` in
  [`data.py`](src/eval/data.py) which also contains the bounding box and knows how
  to render itself onto a video frame.
* Lastly, we also rely heavily on the `shapely` library, to abstract away complex
  geometric computations such as `distance`, `contains`, `project`,
  `intersects`, etc... The `RenderableTrajectory` class has helper methods to
  convert itself to shapely objects.
* We also have a `ShapelyMap` class, which is primarily used for fast video
  rendering of maps. For computing map-based metrics, it's probably easiest to use the
  `trajdata.vec_map` directly, which is also stored in
  `SimulationResult` and allows querying for current lanes, etc..

### Running locally

This part of the codebase is managed by `uv`.

```
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Recommended workflow:

1. First run the wizard normally (after installing it with `uv tool install -e
   src/wizard`) and generating ASL files.
```bash
uv run alpasim_wizard deploy=local topology=1gpu driver=vavam wizard.log_dir=<log_dir>
```
2. Execute this from `src/eval`:
```bash
uv run alpasim-eval  \
  --asl_search_glob=<log_dir>/rollouts/clipgt-d8cbf4ca-b7ff-44bd-a5be-260f736a02fe/15f2c488-10ad-11f0-b123-0242c0a84004/\*\*/\*.asl \
  --config_path=<log_dir>/eval-config.yaml \
  --trajdata_cache_dir=<path_to_alpasim_repo>/data/trafficsim/unified_data_cache \
  --usdz_glob="<path_to_alpasim_repo>/data/nre-artifacts/all-usdzs/**/*.usdz"
```

The environment is shared with that of the main project and is automatically managed by `uv`.

### Overview over the codebase, e.g. for writing

Main components of the codebase:
* [`data.py`](src/eval/data.py) contains most datastructures. Start exploring
  from `SimulationResult` and `ScenarioEvalInput`
* Parsing ASL logs is done in `asl_loader.load_scenario_eval_input_from_asl()` in [`asl_loader.py`](src/eval/asl_loader.py)
* Scorers are implemented in the folder [`scorers`](src/eval/scorers/). If you
  add a new scorer, don't forget to add it to the list in
  [`scorers.__init__.py`](src/eval/scorers/__init__.py)
* Scorers produce metrics per timestamp per rollout. These results are
  aggregated in
  [`processing.py`](src/eval/aggregation/processing.py). As long as
  you conform to the existing datastructure, you probably won't need to touch this.
* Lastly, video generation is done in [`video.py`](src/eval/video.py)

### Building

The eval service is built from the **top-level Dockerfile** at the repo root (same image as other services). Use the main project build and CI; there is no separate eval-only image or `build.sh` in this module. The wizard uses the image produced by the top-level build when running evaluations.


## Online-map evaluation

By default, offroad scoring and the video map overlays use each scene's static USDZ map. Set
`eval.online_map.directory=<dir>` to use exact-artifact online-map sidecars instead. The
directory holds `<artifact_uuid>.online_map.json.gz` or
`<scene_id>/<artifact_uuid>.online_map.json.gz`.

With the directory set, evaluation picks the map source for each scene in this order:

1. The scene's sidecar, if the directory has one. The sidecar takes precedence over the static
   map, even when the static map is usable.
2. Otherwise, the scene's static map. A scene with neither a sidecar nor a usable static map
   fails evaluation.

An ambiguous, mismatched or malformed sidecar always fails evaluation.

Each ego pose uses the snapshot recorded nearest the ego rig;
the selection thresholds are documented in `OnlineMapConfig` (`src/eval/schema.py`). Poses
without a usable snapshot are unknown. Rollouts with unknown steps are excluded from the
aggregate metrics and listed in `results-summary.json`.

A sidecar covers the time from its first to its last snapshot. A rollout can start a little
earlier or run a few steps longer. Those timesteps are outside the scoring window, like
warmup, and are not unknown.

Set `eval.plan_trajectories.enabled=true` to score every plan the driver samples at each
tick. The `plan/...` series travel only in the rollout return, so offline ASL
evaluation does not compute them.
With a map, `plan/map_snapshot_timestamp_us` names the online-map snapshot each
tick's plans were scored on; it is invalid with a static map or where no snapshot covered
the ego. A caller that re-scores those plans, such as a training-time plan
corrector, passes that snapshot to `PlanWorldScorer.score_on_map`.
