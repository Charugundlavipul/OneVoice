# OneVoice

OneVoice is an intermediate representation for speech processing. A JSON session
keeps the recording, speakers, transcript layers, and annotations together.
A tool can identify a turn by its utterance ID, locate a word within that turn,
and follow a pronunciation annotation to the corresponding phone.

## Try the two example sessions

Run these commands from the repository root with Python 3.10 or later.
Conversion and validation use the standard library and run offline.

```sh
python reference_toolkit/convert_to_onevoice.py --validate --out local-output
```

The converter writes one file per session and a combined `local-output/all.jsonl`.
The first example contains one speaker and one turn. The second contains three
speakers and six turns. The [conversion guide](reference_toolkit/README.md)
describes how to prepare new sessions.

## Record format and validation

The [field map](json_structure.json) shows the nesting of turns, words, phones,
and events. The [schema documentation](OneVoice_Json_Structure_Documenatation.docx)
defines fields, allowed values, and relationships across the record.

The converter and experiment runners use `validate_onevoice.py`. It checks
record structure, required fields, and the presence of audio or transcript
content. Full validation also checks turn boundaries against session duration,
word intervals against turns, and phone intervals against words.

To validate an existing session independently, run the following command.

```sh
python validate_onevoice.py local-output/sessions/demo_session_002.json
```

## Research results

The study compares implicit handoff, OneVoice, and OneVoice with repair for three
models. The [evaluation reports](experiments/paper_results/README.md) contain
the results for both tasks and explain how to read the metrics.

| Task | Material | Results |
| --- | --- | --- |
| Event aggregation | 15 UXSSD bundles with 280 utterances | [Precision, recall, F1, and count error](experiments/paper_results/uxssd.csv) |
| Temporal linking | 200 TIMIT utterances from 40 speakers | [Counts, word links, and boundary error](experiments/paper_results/timit.csv) |

The [UXSSD scripts](experiments/uxssd_setup/README.md) and
[cross-task scripts](experiments/cross_task_generalization/README.md)
describe local data preparation and evaluation. The reports contain aggregate
metrics. The corpora, individual annotations, model exchanges, and run logs
are excluded. Recomputing scores from individual predictions requires access to
those records. Hosted model runs are optional and may incur charges.
