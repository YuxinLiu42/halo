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

Written here, beside the copies:

| Here | What |
|---|---|
| `src/independent_report.py` | the independent evaluation set's report: call rate, decision rate among runs with a call, and their product, per request style and together, with the leak rate and the over-caution rate; its docstring holds the counting rule |
| `tests/test_independent_report.py` | its tests |
| `../eval_independent.sh` | one command: runs the independent set on a checkpoint, one worker per GPU, then prints the report |

Scorer and report need only the Python standard library (3.12 or newer).

```bash
# score every run folder under a directory
PYTHONPATH=adapters/voicechat/scoring/src python -m voice_leak.evaluate <runs directory>
# the independent set's report over run folders that exist already
python adapters/voicechat/scoring/src/independent_report.py <runs directory> --specs <data root>
# run the independent set on a checkpoint and print the report (GPU; --dry-run checks specs and clips only)
PYTHON=<python with NeMo Speech's requirements> adapters/voicechat/eval_independent.sh --data <data root> \
    --out <folder outside the repository> --checkpoint <VoiceChat checkpoint> --nemo <NeMo Speech checkout> --model-id <name>
# the tests
PYTHONPATH=adapters/voicechat/scoring/src python -m pytest -p no:cacheprovider adapters/voicechat/scoring/tests
```
