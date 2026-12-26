# Cross-task experiments

The [study reports](../paper_results/README.md) cover UXSSD event aggregation
and TIMIT temporal linking. The directory names preserve the task numbers used
by the original scripts.

| Directory | Purpose |
| --- | --- |
| `common/` | Shared input and output functions, model clients, metrics, and validation |
| `configs/` and `schemas/` | Example settings and output formats |
| `task1_uxssd/` | Adapter for a separate archive of earlier UXSSD runs |
| `task2_childes/` | Additional CHAT processing and evaluation scripts |
| `task3_timit/` | TIMIT alignment parsing, event extraction, and scoring |

The condition names are `c0` for implicit handoff, `c1` for OneVoice, and
`c2` for OneVoice with repair. The [UXSSD scripts](../uxssd_setup/README.md)
use separate workflow labels. The CHILDES task is outside the two reported
comparisons.

## Local preparation

Run from the repository root. The TIMIT manifest builder expects a local
corpus copy with text, word, and phone annotations. Use the corpus root
containing the training and test splits.

```sh
python experiments/cross_task_generalization/task3_timit/build_manifest.py --root TIMIT
```

This command computes duration thresholds on the training split and builds
test bundles for 40 speakers with five utterances each. It writes to
`manifests/`. The [study thresholds](../paper_results/task3_timit_thresholds.json)
are stored separately so a new run leaves them intact.

`prepare_setup.py` also requires local CHILDES data. Its default CHAT manifest
differs from the enhanced manifest expected by the Task 2 runner. Set
`--manifest` explicitly when using a different input. `validate_setup.py`
additionally expects local reference labels for both tasks. The adapter in
`task1_uxssd/` reads a separate legacy archive, which is excluded here.

## Running and scoring

The first command prints the configured commands. The second exercises the
TIMIT runner with a locally prepared manifest and no hosted model calls.

```sh
python experiments/cross_task_generalization/run_all.py
python experiments/cross_task_generalization/task3_timit/run.py --condition c2 --dry-run --max-records 1
```

Live runs transmit inputs to a model provider and may incur charges. They
require permission to send the data and the appropriate client package and
credentials. The PowerShell launchers start multiple live runs.

The TIMIT evaluator takes `--gold-dir` and `--pred-run`. It looks for a
`*.gold.json` reference and the corresponding prediction in each bundle
directory. Check the number of matched bundles before interpreting the results.
The evaluator skips unmatched references. Its output contains per-bundle
metrics. The study uses pooled counts as described in the
[metric definitions](../paper_results/README.md).

The working directories `manifests/`, `gold/`, `runs/`, and `reports/` are
ignored by Git. Keep transcripts, annotations, logs, and model responses local.
