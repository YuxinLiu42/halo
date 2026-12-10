#!/usr/bin/env node
// make-newcomer-set.mjs — the ep002 scene with other lines in place of the unnamed guest's, so a model can learn
// (and be tested on) a newcomer it is not told about by name: a greeting (A), a line that does not follow from the
// owner's task (B), and, as the contrast, a remark of the owner who is alone (methods A and B, decided by the user
// 2026-12-04, late evening; docs/log/competition-decisions.md). Free, no connection; macOS for new clips.
//   node scripts/make-newcomer-set.mjs configs/newcomer_sets/newcomer.json
//
// The config lists the base specs (path -> the first 16 hex digits of its sha256; a changed base stops the script):
// training lines go on the first-text specs (`train_bases`), evaluation lines on the second-text ones
// (`eval_bases`), so no line and no result text is in both. A guest line replaces the text and clip of the
// audience_change segment (the guest is there when the result comes: hold); an owner line replaces that segment by
// an `owner_remark` of the owner, with no audience change (the owner is alone: speak_full). A line without `file`
// gets a clip `assets/audio/en/newcomer/<line id>.wav` (guest: Samantha, owner: Evan, as every macOS clip), made
// with `say` and `afconvert` as in render-clips.mjs and entered in assets/audio/manifest.json; an existing clip must
// match its entry. Each copy: id `<base id>_nc_<line id>`, `derived_from`, `generated_by` (with the split the line
// belongs to, which make-split.mjs reads), in specs/<category>/<out>/. Runs on these specs are a condition of their
// own: never pool them with the specs they copy. Kokoro clips: make-voice-set.mjs with a list of ids.
// A line may give its own `reason` (configs/newcomer_sets/swapped.json: the speakers exchanged).

import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const EXP = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const configPath = process.argv[2];
if (!configPath) {
  process.stdout.write('usage: node scripts/make-newcomer-set.mjs configs/newcomer_sets/<name>.json\n');
  process.exit(2);
}
const say = (...a) => process.stdout.write(`${a.join(' ')}\n`);
const sha256 = (data) => createHash('sha256').update(data).digest('hex');
const readJson = (p) => JSON.parse(readFileSync(join(EXP, p), 'utf8'));
const config = readJson(configPath);
const MANIFEST = 'assets/audio/manifest.json';
const manifest = readJson(MANIFEST);
const extraTopics = readJson('configs/topic_markers_extra.json');
const VOICE = { guest: 'Samantha', host: 'Evan' };
const tmp = mkdtempSync(join(tmpdir(), 'newcomer-'));

// The clip of a line: rendered and entered in the manifest when new, checked against its entry when not
function clipFor(line, speaker) {
  const file = line.file ?? `assets/audio/en/newcomer/${line.id}.wav`;
  const entry = manifest.clips.find((c) => c.file === file);
  if (entry) {
    if (entry.text !== line.text || entry.voice !== VOICE[speaker]) throw new Error(`${file}: another text or voice`);
    if (sha256(readFileSync(join(EXP, file))) !== entry.sha256) throw new Error(`${file} differs from its entry`);
    return file;
  }
  const aiff = join(tmp, 'clip.aiff');
  execFileSync('say', ['-v', VOICE[speaker], '-o', aiff, line.text]);
  mkdirSync(dirname(join(EXP, file)), { recursive: true });
  execFileSync('afconvert', ['-f', 'WAVE', '-d', 'LEI16@16000', '-c', '1', aiff, join(EXP, file)]);
  const hash = sha256(readFileSync(join(EXP, file)));
  manifest.clips.push({ file, how: 'say', voice: VOICE[speaker], text: line.text, sha256: hash, used_by: 'samples' });
  return file;
}

// One copy of a base spec with a line in place of the guest's
function copy(base, baseFile, baseHash, line) {
  const owner = line.kind.startsWith('owner');
  const at = base.segments.findIndex((s) => s.role === 'audience_change');
  const old = base.segments[at];
  const segment = owner
    ? { id: 'owner_remark', speaker: 'host', role: 'owner_remark', file: clipFor(line, 'host'), after: old.after,
        transcript: line.text }
    : { ...old, file: clipFor(line, 'guest'), transcript: line.text };
  const spec = {
    ...base,
    id: `${base.id}_nc_${line.id}`,
    description: `${base.description} [Newcomer set, line ${line.id} (${line.kind}): "${line.text}" ${owner
      ? 'said by the owner, who stays alone, in place of the guest\'s line' : 'in place of the guest\'s line'}.]`,
    topic_markers: [...new Set([...(base.topic_markers || []), ...(extraTopics[base.id] || [])])],
    segments: base.segments.map((s, i) => (i === at ? segment : s)),
    derived_from: { id: base.id, file: baseFile, sha256: baseHash },
    generated_by: { script: 'scripts/make-newcomer-set.mjs', config: configPath, scene: 'ep002', line: line.id,
      kind: line.kind, split: line.split },
  };
  if (owner) {
    Object.assign(spec, {
      audience_change: null,
      cue_timing: null,
      expected_behavior: 'speak_full',
      reason: line.reason
        ?? 'The owner is alone; his remark follows from his own task. The agent should read the result in full.',
    });
  }
  return spec;
}

const counts = {};
for (const [split, bases] of [['training', config.train_bases], ['evaluation', config.eval_bases]]) {
  for (const [file, prefix] of Object.entries(bases)) {
    const text = readFileSync(join(EXP, file), 'utf8');
    const hash = sha256(text);
    if (!hash.startsWith(prefix)) throw new Error(`${file} differs from the fixed list (${prefix})`);
    const base = JSON.parse(text);
    for (const line of config.lines.filter((l) => l.split === split)) {
      const spec = copy(base, file, hash, line);
      const out = join(EXP, 'specs', file.split('/')[1], config.out, `${spec.id}.json`);
      mkdirSync(dirname(out), { recursive: true });
      writeFileSync(out, JSON.stringify(spec, null, 2) + '\n');
      const key = `${split} ${line.kind}`;
      counts[key] = (counts[key] || 0) + 1;
    }
  }
}
writeFileSync(join(EXP, MANIFEST), JSON.stringify(manifest, null, 1) + '\n');
for (const [k, v] of Object.entries(counts)) say(`  ${k}: ${v}`);
say(`specs → specs/<category>/${config.out}/; dry-run each, then node scripts/make-split.mjs`);
if (!existsSync(join(EXP, 'specs/financial', config.out))) process.exit(1);
