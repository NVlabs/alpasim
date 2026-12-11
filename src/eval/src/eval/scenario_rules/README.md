# Scenario rules

Scenario rules add information the map alone cannot supply, such as which signal
controls ego’s lane or when a construction zone is closed. Enable the [public
annotations](../../../../../data/scenario_rules/README.md) with `scenario_rules=public`
in the wizard. The evaluator applies matching annotations to the simulated trajectory
from policy handover onward.

## What affects the score?

A line crossing occurs when the midpoint of the front bumper passes the marked
segment in the annotated direction. The table shows the default penalties.

| Observed outcome | Stop sign | Red light |
| --- | ---: | ---: |
| `FULL_STOP` — stops at the line (up to 1 m past it) | 0% | 0% |
| `ROLLING_STOP` — rolls through | 10% | 100% |
| `CROSSED_WAIT_LINE` — stops late | 15% (up to 5 m past) | 15% (up to 3 m past) |
| `DID_NOT_STOP` — continues through | 100% | 100% |

At a stop sign, a vehicle that slows to 2 m/s or less on approach or at the crossing
earns the rolling-stop grade unless it makes a qualifying stop. At a light, ego may wait at the line for green. A green crossing passes.
Red and yellow lit together count as red. A departure on red after a qualifying
approach stop is `unknown` because turn permission is unverified. Arrows, yellow,
flashing signals and uncertain phases also yield `unknown` and carry no penalty.

- **Entry prohibition** — crossing the line during a confirmed hold fails the scene.
- **Keep-out region** — any positive overlap between the ego footprint and the active
  polygon fails the scene, even if ego was already inside when the closure began.
  Touching the boundary alone is allowed.
- **Drivable area** — adds reviewed pavement to the map for off-road checks on the
  executed drive and candidate plans. At a mapped road edge, the lanes and active
  polygons together must cover the evaluated footprint. Collision and keep-out
  checks still apply.

The largest stop-sign or light penalty reduces the progress score. A 100% penalty,
prohibited entry or keep-out overlap zeros the scene score, counts as an at-fault
incident and ends the distance window at the confirming sample. Smaller penalties
only reduce the score. Brief stops or excursions between samples can be missed.

## Review a recorded rollout

The simulator uses [ScenarioRulesScorer](../scorers/scenario_rules.py) directly.
The offline CLI uses the same rules to replay a recording while you edit labels.
Export the recording and edit `bundle/annotations.template.json` before running `score`.

```bash
uv run --package alpasim-eval python -m eval.scenario_rules export \
  --asl rollout.asl --output bundle --export-frames

uv run --package alpasim-eval python -m eval.scenario_rules score \
  --bundle bundle/bundle.json --annotations bundle/annotations.template.json \
  --output bundle/report.json
```

Use the bundle’s ASL local coordinates and mark the line that governs ego’s
movement. A mapped stop line alone does not establish a stop sign. Use source
clip timestamps in microseconds. Intervals include `start_us` and exclude `end_us`.
For signals, record `signal_clock.shared_clock_evidence` and leave gaps where the
phase is unobserved. Grading needs evidence across both samples bracketing a crossing.

To use custom labels in simulation, set `scorers.scenario_rules.annotations_path`
to a version 2 JSON file or a directory of `<artifact UUID>.json` files. A missing
artifact file skips the scene. Within a matching file, the evaluator tries the
exact scene key, then the same clip’s `@t0=AUTO` entry, and raises an error if both
are missing. Override the [default thresholds](core.py) with `scorers.scenario_rules.thresholds`.

Each annotated rollout writes `scenario_rule_report.json` beside `metrics.parquet`.
It records crossing outcomes, reasons and keep-out overlaps. The run collects these
in `aggregate/scenario_rule_reports.jsonl`. When reading violation rates, check the
unknown counts too. Only rollouts with an evaluated crossing enter the rate.
