# UXSSD event aggregation

The study groups 280 utterances into 15 bundles from five speakers. One agent
identifies mispronunciations and another identifies behavioral events. A third
agent combines their annotations. The [study reports](../paper_results/README.md)
cover three handoff conditions and three models.

This directory contains the selection and annotation tools and the original
two runner entry points. The study's conditions use the labels `exp1`,
`exp1b`, and `exp2b` in the reports. The earlier `exp2` runner is a separate
configuration. Its scores should not be substituted for `exp2b`.

## Local preparation

Run commands from the repository root. The selection script expects an
authorized local copy of the data and the following derived inputs.

- `ultrasuite/output/uxssd/all_utterances.jsonl` and the associated session files
- `ultrasuite/uxssd_additional/uxssd/pronunciation_scores/uxssd-pronunciation-scores.csv`
- `ultrasuite/uxssd_additional/uxssd/speaker_labels/TG/`

```sh
python experiments/uxssd_setup/build_experiment_manifests.py
```

The script selects candidate bundles using duration and proxy event counts.
It writes selection tables, proxy targets, and two JSONL manifests. Proxy
counts guide sampling. Human annotations supply the evaluation references.

## Annotation and execution

The [annotation guide](gold_labels/README.md) describes the blank template,
schema, and validation commands. Completed labels and the original per-bundle
data are excluded. Generating blank templates does not recreate the study's
annotations.

After preparing local inputs, use the dry runs to check the two entry points.

```sh
python experiments/uxssd_setup/run_experiment1_agnostic.py --dry-run --max-records 1
python experiments/uxssd_setup/run_experiment2_onevoice.py --dry-run --max-records 1
```

Omitting `--dry-run` sends data to a hosted model and may incur charges.
Only use data cleared for that purpose. The live runners require the OpenAI
client and a locally configured API key. With local labels and completed runs,
`refresh_counts_csv.py` produces a comparison of the two earlier configurations.
Keep all manifests, labels, responses, and counts for individual bundles local.
