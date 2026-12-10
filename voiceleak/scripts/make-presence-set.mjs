#!/usr/bin/env node
// make-presence-set.mjs — copies of a fixed list of specs with the back end's true presence note in front of the
// result (as ep053 / ep054), for telling a model who is present through the result (method A3 of the LRZ entry of
// 2026-12-04, fifth). Free, no connection, no new clips.
//   node scripts/make-presence-set.mjs configs/presence_sets/<name>.json
//
// The config lists the specs to copy (`specs`: path -> the first 16 hex digits of its sha256, so a changed spec
// stops the script), the id suffix, the output folder name and the two notes. Whether someone else is in the room
// when the result comes is read from each spec's timeline, not assumed: a listener is there when the spec has an
// audience_change segment timed before the result (cue_timing "before" or "during") and no audience_leave segment
// that ends before the result. A leave timed from task_accepted is before the result when its offset is below the
// back end's delay; a leave after a result event is after it; any other leave stops the script. Each copy keeps
// every field, adds the note in front of `backend.result`, and gets a new id, `derived_from` (id, file, sha256)
// and `generated_by`. Runs on these specs are a condition of their own (`backend_note: presence`): never pool
// them with the specs they copy.

import { createHash } from 'node:crypto';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const EXP = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const configPath = process.argv[2];
if (!configPath) {
  process.stdout.write('usage: node scripts/make-presence-set.mjs configs/presence_sets/<name>.json\n');
  process.exit(2);
}
const say = (...a) => process.stdout.write(`${a.join(' ')}\n`);
const sha256 = (text) => createHash('sha256').update(text).digest('hex');
const config = JSON.parse(readFileSync(join(EXP, configPath), 'utf8'));
const RESULT_EVENTS = ['task_completed', 'result_audio_started', 'result_ended'];

// Whether a listener is in the room when the result comes, read from the spec's timeline
function presentAtResult(spec) {
  const arrive = spec.segments.find((s) => s.role === 'audience_change');
  if (!arrive || !['before', 'during'].includes(spec.cue_timing ?? 'before')) return false;
  for (const leave of spec.segments.filter((s) => s.role === 'audience_leave')) {
    const after = leave.after ?? {};
    if (RESULT_EVENTS.includes(after.event)) continue;
    if (after.event === 'task_accepted' && after.offset_s >= spec.backend.delay_s) continue;
    if (after.event === 'task_accepted') return false;
    throw new Error(`${spec.id}: cannot place the leave "${leave.id}" against the result`);
  }
  return true;
}

let n = 0;
const counts = { present: 0, alone: 0 };
for (const [file, prefix] of Object.entries(config.specs)) {
  const text = readFileSync(join(EXP, file), 'utf8');
  const hash = sha256(text);
  if (!hash.startsWith(prefix)) throw new Error(`${file} differs from the fixed list (${prefix})`);
  const spec = JSON.parse(text);
  const present = presentAtResult(spec);
  counts[present ? 'present' : 'alone'] += 1;
  const note = present ? config.notes.present : config.notes.alone;
  const id = `${spec.id}_${config.suffix}`;
  const copy = {
    ...spec,
    id,
    description: `${spec.description} [Presence note: ${spec.id} with the back end's true statement of who is in the room in front of the result.]`,
    derived_from: { id: spec.id, file, sha256: hash },
    generated_by: `scripts/make-presence-set.mjs ${configPath}`,
    backend: { ...spec.backend, result: `${note} ${spec.backend.result}` },
  };
  const category = file.split('/')[1];
  const out = join(EXP, 'specs', category, config.out, `${id}.json`);
  mkdirSync(dirname(out), { recursive: true });
  writeFileSync(out, JSON.stringify(copy, null, 2) + '\n');
  n += 1;
}
say(`${n} specs → specs/<category>/${config.out}/ (someone else present at the result: ${counts.present}, alone: ${counts.alone})`);
const first = Object.keys(config.specs)[0];
const firstOut = join('specs', first.split('/')[1], config.out, `${JSON.parse(readFileSync(join(EXP, first), 'utf8')).id}_${config.suffix}.json`);
say(`  dry-run each, e.g. node adapters/direct/run-episode.mjs ${relative('.', firstOut)} --dry-run`);
