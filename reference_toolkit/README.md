# Converting speech annotations

The converter uses the audio filename stem as the session ID. For example,
`demo_session_001.wav` and `demo_session_001.TextGrid` belong to the same
session. Give each recording a distinct stem, including recordings in
different subdirectories.

## Example sessions

Run from the repository root.

```sh
python reference_toolkit/convert_to_onevoice.py --out local-output --validate
```

Open `local-output/sessions/demo_session_001.json` to see a single turn with a
reading prompt and aligned phones. In `demo_session_002.json`, the speaker ID
on each of six turns refers to one of three entries in the speaker list.
The combined `local-output/all.jsonl` contains one session per line.

## Preparing new inputs

Use a separate working folder, such as `local-output/corpus`. Copy the two files
in `templates/` into its `templates/` subdirectory and edit them for the corpus.
Put recordings under `input/audio/`. Add other files as available.

| Folder | Input | How the converter uses it |
| --- | --- | --- |
| `input/audio/` | Audio files | Sets the session ID and reads the sampling rate and duration from WAV headers when available. |
| `input/diarization/` | RTTM speaker segments | Sets speaker identities and turn boundaries. |
| `input/transcripts/` | Plain text | Assigns transcript lines to turns in order. |
| `input/cha/` | CHAT transcripts | Supplies utterance text when plain text is absent and speaker codes when RTTM is absent. |
| `input/prompts/` | Plain text | Assigns reading prompts to the reference transcript layer. |
| `input/textgrid/` | Praat TextGrids | Reads word and phone intervals from named tiers. |

```sh
python reference_toolkit/convert_to_onevoice.py --root local-output/corpus --speaker-details local-output/corpus/templates/speaker_details.csv --dataset-metadata local-output/corpus/templates/dataset_metadata.json --out local-output/records --validate
```

The default output path, `reference_toolkit/output/`, contains the tracked
examples. Use a separate `--out` directory for personal data. The session date
comes from the audio file's modification time and can change after a checkout.

## Interpreting a conversion

CHAT main tiers and their indented continuations supply the utterance text.
Headers and dependent tiers are excluded. If RTTM is absent, a single CHAT
utterance spans the WAV duration when available. Multiple CHAT utterances
without turn boundaries remain untimed.

For timed turns the converter assigns words by their midpoints. It places each
phone under the word with the greatest positive overlap. A missing phone tier
leaves the phone lists empty. Phones without an overlapping word have no
nested entry. Inspect the original alignment when those intervals matter.

The converter initializes event lists as placeholders. When sharing reviewed
annotations, follow the convention in the paper. Omit the behavioral event
field for an unassessed turn and use an empty list when an annotator found no
events. Both forms pass validation.
