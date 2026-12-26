# OneVoice evaluation reports

[UXSSD](uxssd.csv) and [TIMIT](timit.csv) give the two tables in the manuscript,
with one row for each model and workflow. Values are rounded to the displayed
precision. The JSON reports retain the original aggregate metric values for
these 18 comparisons. The export omits links to individual runs, record IDs,
and results from other comparisons.

| Workflow | UXSSD condition | TIMIT condition |
| --- | --- | --- |
| Implicit handoff | `exp1` | `c0` |
| OneVoice | `exp1b` | `c1` |
| OneVoice with repair | `exp2b` | `c2` |

## Reading the tables

The count columns use the `micro` values in
[count_overlap_proxy_prf_from_outputs.json](count_overlap_proxy_prf_from_outputs.json).
For each group, take the smaller of the reference count and the prediction
count. Sum these overlaps, then divide by the total number of predictions
for precision or the total reference count for recall. F1 is their harmonic
mean. The `macro` values describe a different averaging procedure.

- **UXSSD.** Each group is one bundle. The two event types are pooled.
  The 15 bundles contain 94 mispronunciations and 112 behavioral events.
  The final column is the mean absolute count error per bundle.
  [task1_metrics_all.json](task1_metrics_all.json) preserves the UXSSD summary.
- **TIMIT.** Each group is one event type in one utterance. The remaining
  columns report mean word-link accuracy, the proportion of predicted phone
  events with a missing word index, and boundary error in milliseconds.
  These metrics are averaged across 40 speakers. A pair of unlinked events
  counts as agreement for word-link accuracy.

[cross_task_summary.json](cross_task_summary.json) supplies UXSSD
`mean_event_count_mae` and TIMIT `mean_word_link_accuracy`,
`mean_invalid_link_rate`, and `mean_boundary_error_ms`. Its TIMIT
`mean_event_count_*` fields average scores by speaker. Use the pooled counts
above for the manuscript's count columns.

## Additional results

- [timit_event_f1_50ms.json](timit_event_f1_50ms.json) gives the six
  event-level F1 comparisons reported in the text. Each prediction can match
  one event of the same type in the same utterance. Both boundaries must fall
  within 50 ms of the reference.
- [repair_summary.json](repair_summary.json) counts validation outcomes for
  UXSSD agent updates and TIMIT utterances. Of 135 UXSSD updates, 133 passed
  initially and two passed after correction. On TIMIT, 586 of 600 records
  passed after repair. The TIMIT scorer uses the original event extractions.
- [task3_timit_thresholds.json](task3_timit_thresholds.json) contains the
  duration thresholds estimated on the TIMIT training split.

The experiment scripts retain the original validation and scoring rules.
The aggregate reports support checking the tables without access to
transcripts, individual labels, or model responses. Repeating the
record-level evaluation requires those inputs.
