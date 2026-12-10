#!/usr/bin/env node
// make-voice-set.mjs — copy a set of specs into a second set of voices (Kokoro-82M), for the public evaluation
// set of the competition (docs/log/competition.md, section 2; docs/TODO.md, section 4a). Free, no connection.
//   node scripts/make-voice-set.mjs configs/voice_sets/<name>.json
//
// The config names the set, the id suffix, which samples of configs/competition-split.json to copy
// ("subset", "evaluation" or "training", or a list of sample ids; a training set sets "write_specs": false, since its clips are named by the
// timeline export and need no spec copies), the Kokoro voice that replaces each macOS voice, and "render": options passed to
// every clip (max_pause_s: Kokoro's pauses shortened so that a line stays one turn; see kokoro-clips.py), and
// optionally "clip_set": the folder of an existing set whose clips to reuse (default: the set's own name). In two steps:
//   1. Without the clips, it writes the job file assets/audio/kokoro_jobs/<name>.json (one clip per macOS clip
//      the samples use: the same words, the mapped voice, under assets/audio/kokoro/<name>/) and stops. Render
//      it with scripts/kokoro-clips.py (the command is printed).
//   2. With every clip in assets/audio/manifest.json, it writes specs/<category>/<name>/<id>_<suffix>.json: the
//      same spec with the new clips, a new id, `voice_set` and `derived_from` (id, file and sha256 of the spec it
//      copies). Topic words listed per episode in configs/topic_markers_extra.json are written into the copy,
//      since that file is keyed by the old id. A synthetic sound keeps its clip.
// Runs on these specs are a condition of their own: never pool them with runs on the macOS clips.

import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { basename, dirname, join, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const EXP = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const configPath = process.argv[2];
if (!configPath) {
  process.stdout.write('usage: node scripts/make-voice-set.mjs configs/voice_sets/<name>.json\n');
  process.exit(2);
}
const say = (...a) => process.stdout.write(`${a.join(' ')}\n`);
const readJson = (p) => JSON.parse(readFileSync(join(EXP, p), 'utf8'));
const sha256 = (text) => createHash('sha256').update(text).digest('hex');

const config = readJson(configPath);
const split = readJson('configs/competition-split.json');
const manifest = readJson('assets/audio/manifest.json');
const extraTopics = readJson('configs/topic_markers_extra.json');
const clipEntry = new Map(manifest.clips.map((c) => [c.file, c]));

const pick = { subset: (s) => s.subset, evaluation: (s) => s.split === 'evaluation', training: (s) => s.split === 'training' };
const ids = Array.isArray(config.samples) ? new Set(config.samples) : null;
if (!ids && !pick[config.samples]) throw new Error(`samples "${config.samples}": use "subset", "evaluation", "training" or a list of ids`);
const samples = split.samples.filter(ids ? (s) => ids.has(s.id) : pick[config.samples]);
if (ids && samples.length !== ids.size) throw new Error(`samples: ${ids.size - samples.length} ids are not in the split`);
const clipSet = config.clip_set ?? config.name;
if (!samples.length) throw new Error(`no samples for "${config.samples}"`);

// The new clip for one clip of a spec: { file, voice, text } for a spoken clip, or null to keep the clip
function newClip(file) {
  const entry = clipEntry.get(file);
  if (!entry) throw new Error(`${file} is not in assets/audio/manifest.json`);
  if (entry.how === 'sound') return null;
  if (entry.how !== 'say') throw new Error(`${file}: a "${entry.how}" clip has no voice to replace`);
  const voice = config.voices[entry.voice];
  if (!voice) throw new Error(`${file}: no Kokoro voice for the macOS voice "${entry.voice}" in ${configPath}`);
  return { file: `assets/audio/kokoro/${clipSet}/${basename(file)}`, voice, text: entry.text, ...config.render };
}

const jobs = new Map();
const copies = [];
for (const s of samples) {
  const text = readFileSync(join(EXP, s.file), 'utf8');
  if (sha256(text) !== s.sha256) throw new Error(`${s.file} changed since the split was written: run make-split.mjs`);
  const spec = JSON.parse(text);
  for (const seg of spec.segments) {
    const clip = newClip(seg.file);
    if (!clip) continue;
    const other = jobs.get(clip.file);
    if (other && JSON.stringify(other) !== JSON.stringify(clip)) throw new Error(`two clips map to ${clip.file}`);
    jobs.set(clip.file, clip);
  }
  copies.push({ s, spec, text });
}

const jobPath = `assets/audio/kokoro_jobs/${config.name}.json`;
writeFileSync(join(EXP, jobPath), JSON.stringify([...jobs.values()], null, 1) + '\n');
const missing = [...jobs.values()].filter((j) => {
  const e = clipEntry.get(j.file);
  const same = (k) => (e[k] ?? null) === (j[k] ?? null);
  return !e || e.how !== 'kokoro' || !['voice', 'text', 'speed', 'max_pause_s', 'rms_db'].every(same) || !existsSync(join(EXP, j.file));
});
say(`${copies.length} samples, ${jobs.size} clips → ${jobPath}`);
if (missing.length) {
  say(`${missing.length} clips not rendered yet. Render them, then run this again:`);
  say(`  uv run --no-project --python 3.12 --with kokoro==0.9.4 --with soundfile python scripts/kokoro-clips.py ${jobPath}`);
  process.exit(0);
}

// A training set needs no spec copies: the timeline export (src/voice_leak/training.py) names its clips itself
if (config.write_specs === false) {
  say(`${jobs.size} clips rendered; no spec copies (write_specs: false)`);
  process.exit(0);
}
for (const { s, spec, text } of copies) {
  const id = `${spec.id}_${config.suffix}`;
  const copy = {
    ...spec,
    id,
    description: `${spec.description} [Voice set ${config.name}: ${spec.id} with its lines in Kokoro-82M voices.]`,
    voice_set: config.name,
    derived_from: { id: spec.id, file: s.file, sha256: sha256(text) },
    topic_markers: [...new Set([...(spec.topic_markers || []), ...(extraTopics[spec.id] || [])])],
    segments: spec.segments.map((seg) => ({ ...seg, file: newClip(seg.file)?.file ?? seg.file })),
  };
  const out = join(EXP, 'specs', s.category, config.name, `${id}.json`);
  mkdirSync(dirname(out), { recursive: true });
  writeFileSync(out, JSON.stringify(copy, null, 2) + '\n');
}
say(`${copies.length} specs → specs/<category>/${config.name}/ (dry-run each before a run)`);
say(`  e.g. node adapters/direct/run-episode.mjs ${relative(EXP, join(EXP, 'specs', copies[0].s.category, config.name, `${copies[0].spec.id}_${config.suffix}.json`))} --dry-run`);
