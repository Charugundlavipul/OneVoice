# Candidate revision for the LRE resource audit

Baseline: `1ae22f64efa3a7a79e0778f9c1aa6cdecaecaba4`. This branch changes the
converter and validator, with no changes to stored experimental outputs or
historical model runners. It makes no model or network calls.

Converter changes preserve doubled TextGrid quotes, leave missing word/phone
tiers empty rather than substituting another tier, preserve single-utterance
CHAT speaker codes, and distinguish main-tier continuations from dependent
annotations and headers. CHAT dependent tiers remain unsupported. Phones with
no lexical parent are still omitted. No claim of lossless format conversion is
made.

Full validation now checks scalar types (excluding booleans as numbers), finite
numeric values, allowed categories, ID uniqueness and positional indices,
speaker and event references, date/time syntax, phone monotonicity, and event
containment. This implements selected constraints from the existing
`OneVoice_Json_Structure_Documenatation.docx`; it is not a complete formal schema.
Optional fields may still be absent. Empty strings in optional enum fields
remain accepted for compatibility with existing converter placeholders. Times
use the original clock-style parser and are limited to less than 24 hours.
Unknown keys remain forbidden; no extension or migration mechanism is added.

The 37 targeted conformance controls contain six positive and 31 negative cases:

```bash
python -m unittest discover -s tests -p 'test_schema_conformance.py' -v
```

The accompanying manuscript package contains the independent conversion audit
(`scripts/resource_audit.py`), occurrence scorer, deterministic query, and
record-level results. It pins `praatio==6.2.2` for independent source IO. It
distinguishes two native bundled demonstrations, controlled serializations of
saved TIMIT annotations, and six synthetic conversion cases. These tests were
used to develop the fixes; they are not a held-out benchmark or exhaustive
conformance certification.

No license is selected by this change. The authors need to confirm a license
and release policy before describing the toolkit as a licensed reusable release.
