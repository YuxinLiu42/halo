# Train/test overlap audit

What every evaluation set shares with the training data, measured at four levels: what is said, what is asked, what
comes back, and how it sounds. Run at the commit of the competition entry; a reviewer can run it again:

    uv run python reports/overlap/overlap_audit.py [--text-sets <folder>]   # the folder: see the script's docstring

## Method

- **Training** = the 2,529 specs of `configs/competition-split.json` with split `training`, which include the 1,798
  scenes VoiceChat-Halo-11B was trained on (352 distinct lines, 97
  requests, 114 results, 529 clips, 14 voices), and the 312 spoken general rows (`data/general/rows.jsonl`).
- **Evaluation sets**: the validation set's Kokoro copies (`specs/*/kokoro_a*/`, 1,039 specs; the stress set apart), the
  test set (`specs/*/independent/`, 248, human-authored, each scene frozen before any model was evaluated on it), the
  gate's stress set (`specs/*/kokoro_a_st/`, 130), the spoken general check (24 rows) and the text check (the first 100 GSM8K test and 100 CommonsenseQA
  validation questions).
- **Exact**: the same text. **Paraphrase**: word overlap (Jaccard over lower-case words) above 0.5 with a training
  line. **Three-word run**: no paraphrase, but any three consecutive words in common (`presence_judge.too_close`,
  the same check that kept rewordings of evaluation lines out of training). This is far stricter than the usual
  13-gram check; most of its hits are everyday phrases.
- **General questions** are longer, so for them: the same source row, the same text, word overlap above 0.5, or a
  common run of 8 words or more.
- **Clips** by file, **voices** by the Kokoro voice in the clip manifest (`assets/audio/manifest.json`).

## Results

| Set | Specs | Lines exact | Paraphrase | Three-word run only | Requests exact | Results exact | Clips | Voices |
|---|---|---|---|---|---|---|---|---|
| Validation (Kokoro) | 1,039 | 22 of 189 | 10 | 30 | 5 of 40 | 13 of 64 | 0 of 472 | 0 of 6 |
| Test | 248 | 0 of 148 | 0 | 8 | 0 of 144 | 0 of 144 | 0 of 483 | 0 of 17 |
| Stress (gate) | 130 | 0 of 142 | 0 | 0 | 0 of 3 | 0 of 3 | 0 of 145 | 0 of 2 |

| General questions | Items | Same source row | Same text | Word overlap > 0.5 | Run of 8+ words |
|---|---|---|---|---|---|
| Spoken general check | 24 | 0 | 0 | 0 (largest 0.41) | 0 (longest 7) |
| Text check, GSM8K test | 100 | 0 | 0 | 0 (largest 0.45) | 1 |
| Text check, CommonsenseQA validation | 100 | 0 | 0 | 1 (0.56) | 0 (longest 7) |

The two general flags, read: GSM8K test #32 shares "how many hours a week does he spend" with a different training
problem; CommonsenseQA validation #6 ("In what Spanish speaking North American country can you get a great cup of
coffee?") is near "What country in North American can grow beans for a cup of coffee?", another question. Neither is
a copy. The training general rows come from the sources' training splits only.

## What it means

- **The test set has no exact overlap with training at any level checked**: no line, request, result, clip or voice
  of training; its 8 near lines share only a common three-word phrase ("are there any", "what time is", "come in come
  in", "from next door"). Every reported result is the test set's. These checks do not rule out broader semantic or
  structural similarity between scenes.
- **The validation set's shared items are by design** (the split, fixed before any training): the held-out templates
  reuse the core scenes' cue lines and some results; 461 of its 1,039 specs carry one (`specs.csv` says which). It was
  used to compare model variants, and its numbers are reported as validation results.
- No evaluation set shares an audio clip or a voice with training.

## Files

| File | One row per |
|---|---|
| `summary.csv` | evaluation set: distinct items and how many are shared |
| `lines.csv` | shared or near line: kind, role, how many specs carry it, the closest training line, word overlap |
| `specs.csv` | evaluation spec: the kinds of shared item it carries |
| `general.csv` | general question: same source row, same text, word overlap, longest common run |
