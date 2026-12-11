# Public scenario-rule sidecars

We screened all 3,433 artifacts in the public scene catalogs and identified 182 that need scenario rules.

Add `scenario_rules=public` to an `alpasim_wizard` command to enable these rules. The wizard copies matching annotations from `data/scenario_rules/annotations` into the run directory so runtime evaluation and re-evaluation use the same files. Scenes without a matching rule skip special handling.

From the repository root, score an exported rollout with

```bash
uv run --package alpasim-eval python -m eval.scenario_rules score \
  --bundle /path/to/bundle.json --annotations data/scenario_rules/annotations \
  --output /tmp/scenario-rule-report.json
```

The [evaluator guide](../../src/eval/src/eval/scenario_rules/README.md) explains how to export a rollout and how the rules are scored.
