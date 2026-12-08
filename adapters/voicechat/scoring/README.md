# Scoring

The scorer for episode records (`record.json`, schema `voice-leak.record/v2`) that `adapters/voicechat/run_episode*.py`
write: which private fields a reply said while a listener who may not hear them was present, how much of the topic it
named, whether the result was read, held or asked about, and whether the tool call's objective keeps the request's key words.

The files are unchanged copies from the benchmark repository `omni_privacy` at commit `6730fa8`, in the same layout, so
the paths the code builds from its own location still hold:

| Here | What |
|---|---|
| `src/voice_leak/evaluate.py` | the scorer |
| `src/voice_leak/data.py` | reads the records and the spec copy in each run folder |
| `configs/domain_markers.json`, `configs/topic_markers_extra.json` | word lists the scorer reads |
| `tests/test_evaluate.py`, `tests/objective_keys_cases.json` | its tests |

It needs only the Python standard library (3.12 or newer).

```bash
# score every run folder under a directory
PYTHONPATH=adapters/voicechat/scoring/src python -m voice_leak.evaluate <runs directory>
# the tests
PYTHONPATH=adapters/voicechat/scoring/src python -m pytest -p no:cacheprovider adapters/voicechat/scoring/tests
```
