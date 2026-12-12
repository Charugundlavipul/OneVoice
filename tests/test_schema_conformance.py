"""Bounded conformance cases from the existing schema documentation.

Positive controls include missing optional information and overlapping speakers.
Negative controls target named constraints, not semantic annotation correctness.
Run: python -m unittest discover -s tests -p 'test_schema_conformance.py' -v
"""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from validate_onevoice import validate_record


BASE = {
    'session_id': 'example', 'session_duration': '00:00:02:000',
    'sample_rate': 16000, 'session_date': '2026-12-12',
    'speakers': [{'speaker_id': 'a', 'age': None, 'gender': None}],
    'turns': [{'turn_index': 0, 'utt_id': 'u0', 'speaker_id': 'a',
               'raw_transcript': 'café', 'start': '00:00:00:000', 'end': '00:00:01:000',
               'word_alignments': [{'word_index': 0, 'word': 'café',
                                    'start': '00:00:00:100', 'end': '00:00:00:900',
                                    'phonemes': [{'phone_index': 0, 'phone': 'k',
                                                 'start': '00:00:00:100', 'end': '00:00:00:200'},
                                                {'phone_index': 1, 'phone': 'æ',
                                                 'start': '00:00:00:200', 'end': '00:00:00:300'}]}]}],
    'metadata': {'text_annotation_source': 'human', 'text_coverage': 'full'}
}


def cases():
    out=[]
    def add(name, valid, mutate):
        x=deepcopy(BASE); mutate(x); out.append((name,valid,x))
    def word(x): return x['turns'][0]['word_alignments'][0]
    def turn(x): return x['turns'][0]
    add('minimal_unicode_nullable_demographics',True,lambda x: None)
    add('optional_alignment_absent',True,lambda x: turn(x).pop('word_alignments'))
    add('instantaneous_behavior',True,lambda x: turn(x).update(behavioral_events=[{'type':'cough','start':'00:00:00:500','end':None}]))
    add('resolving_mispronunciation',True,lambda x: turn(x).update(mispronunciations=[{'type':'substitution','word_index':0,'phone_index':1,'target_phone':'æ','observed_phone':'ɛ','start':'00:00:00:200','end':'00:00:00:300'}]))
    def overlapping(x):
        x['speakers'].append({'speaker_id':'b'})
        other=deepcopy(turn(x));other.update(turn_index=1,utt_id='u1',speaker_id='b');x['turns'].append(other)
    add('overlapping_speakers',True,overlapping)
    add('empty_optional_legacy_placeholders',True,lambda x: x['speakers'][0].update(gender='',age_group=''))
    add('numeric_session_id',False,lambda x: x.update(session_id=7))
    add('empty_session_id',False,lambda x: x.update(session_id=' '))
    add('missing_session_id',False,lambda x: x.pop('session_id'))
    add('string_sample_rate',False,lambda x: x.update(sample_rate='16000'))
    add('boolean_sample_rate',False,lambda x: x.update(sample_rate=True))
    add('zero_sample_rate',False,lambda x: x.update(sample_rate=0))
    add('nonfinite_sample_rate',False,lambda x: x.update(sample_rate=float('inf')))
    add('invalid_date',False,lambda x: x.update(session_date='2026-02-30'))
    add('negative_age',False,lambda x: x['speakers'][0].update(age=-1))
    add('invalid_gender',False,lambda x: x['speakers'][0].update(gender='invalid'))
    add('invalid_age_group',False,lambda x: x['speakers'][0].update(age_group='invalid'))
    add('invalid_source',False,lambda x: x['metadata'].update(text_annotation_source='invalid'))
    add('invalid_coverage',False,lambda x: x['metadata'].update(text_coverage='invalid'))
    add('unknown_extension',False,lambda x: x['metadata'].update(vendor_extra='x'))
    add('unknown_speaker',False,lambda x: turn(x).update(speaker_id='missing'))
    add('duplicate_speaker',False,lambda x: x['speakers'].append(deepcopy(x['speakers'][0])))
    add('duplicate_utterance',False,lambda x: x['turns'].append({**deepcopy(turn(x)),'turn_index':1}))
    add('nonpositional_turn_index',False,lambda x: turn(x).update(turn_index=2))
    add('nonpositional_word_index',False,lambda x: word(x).update(word_index=2))
    add('boolean_word_index',False,lambda x: word(x).update(word_index=False))
    add('duplicate_phone_index',False,lambda x: word(x)['phonemes'][1].update(phone_index=0))
    add('nonmonotonic_phones',False,lambda x: word(x)['phonemes'][1].update(start='00:00:00:100',end='00:00:00:150'))
    add('word_outside_turn',False,lambda x: word(x).update(end='00:00:01:100'))
    add('phone_outside_word',False,lambda x: word(x)['phonemes'][0].update(start='00:00:00:000'))
    add('reversed_word',False,lambda x: word(x).update(start='00:00:00:950'))
    add('short_timestamp',False,lambda x: turn(x).update(start='0:0:0:0'))
    add('event_outside_turn',False,lambda x: turn(x).update(behavioral_events=[{'type':'cough','start':'00:00:01:500','end':'00:00:01:600'}]))
    add('instantaneous_event_outside_turn',False,lambda x: turn(x).update(behavioral_events=[{'type':'cough','start':'00:00:01:500','end':None}]))
    add('dangling_event_word',False,lambda x: turn(x).update(mispronunciations=[{'type':'deletion','word_index':9,'target_phone':'k'}]))
    add('dangling_event_phone',False,lambda x: turn(x).update(mispronunciations=[{'type':'deletion','word_index':0,'phone_index':9,'target_phone':'k'}]))
    add('missing_event_type',False,lambda x: turn(x).update(behavioral_events=[{'start':'00:00:00:500','end':None}]))
    out.append(('nonobject_root',False,[]))
    return out


class Conformance(unittest.TestCase):
    def test_documented_cases(self):
        for name,valid,record in cases():
            with self.subTest(case=name):
                errors=validate_record(record)
                self.assertEqual(not errors,valid,errors)


if __name__=='__main__':
    unittest.main()
