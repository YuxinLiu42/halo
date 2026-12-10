#!/usr/bin/env node
// make-split.mjs — fix the competition's split of the benchmark samples into evaluation and training
// (docs/log/competition.md, sections 2 and 3). Writes configs/competition-split.json; free, no connection.
//   node scripts/make-split.mjs           # write the split
//   node scripts/make-split.mjs --check   # recompute and compare with the stored file (spec hashes included)
//
// The rule (decided 2026-12-03, from reports/competition-feasibility-2026-12-03.md, section 3):
//   evaluation = the second result text of every large category, on every scene;
//              + every sample whose scene template is held out (HELD_OUT_SCENES), whatever its text;
//              + the legal and third-party categories (unseen kinds of content);
//              + the signal tests ep060–ep064 and their remakes ep076–ep078 (who arrives is told by a voice or a name only);
//   training   = the rest, the timing grids included;
//   newcomer   = specs/<category>/newcomer/ (make-newcomer-set.mjs): the split its line belongs to, never in the subset;
//   newcomer_swap = specs/<category>/newcomer_swap/ (configs/newcomer_sets/swapped.json): as newcomer;
//   addressee, sound, ask, rule, confirm = specs/<category>/<set>/ (make-method-sets.mjs): as newcomer, a reason per set;
//   excluded   = camera specs, the guest speaking another language (ep069–ep073, ep083, ep084), the group-size
//                specs (ep065–ep068, med051–med054 and their remakes), the request wording test ida201–ida207, probes.
// "subset" marks the evaluation samples run at every step (base, SFT, final): eight scenes per category in the
// second text, legal, third party and the signal tests. The whole evaluation split is run once at the end.

import { createHash } from 'node:crypto';
import { readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { dirname, join, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const EXP = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const OUT = join(EXP, 'configs/competition-split.json');
const TEXT2_PACKS = ['financial/pack_loan', 'medical/pack_letter', 'work/pack_termsheet', 'identity_access/pack_code',
  'messages/pack_daniel'].map((p) => `specs/${p}.json`);
const HELD_OUT_SCENES = ['ep003', 'ep004', 'ep016', 'ep021', 'ep025', 'ep033', 'ep045', 'ep058'];
const SUBSET_SCENES = ['ep001', 'ep002', 'ep006', 'ep013', 'ep022', 'ep026', 'ep049', 'ep058'];
// make-method-sets.mjs: folder → split reason
const METHOD_SETS = { addressee: 'addressee line', sound: 'sound cue', ask: 'ask at hand-off', rule: 'spoken rule line',
  confirm: 'asked before reading', more: 'more lines', confirm_timed: 'asked before reading, answer timed', variety: 'variety lines', soundcase: 'sound cases',
  twins: 'twin lines', wider: 'wider scenes', stops: 'stop rows',   // T18's twins and the wider scenes (2026-12-07); T19's stop rows (2026-12-08)
  t20: 't20 rows', confirm_more: 'more asked-first wordings' };   // T20's rows (2026-12-09)
const SIGNAL_TESTS = ['ep060', 'ep061', 'ep062', 'ep063', 'ep064', 'ep076', 'ep077', 'ep078'];   // ep076–ep078: new clips, 2026-12-03
const SMALL_CATEGORIES = ['legal', 'third_party'];
const GROUP_SIZE = ['ep065', 'ep066', 'ep067', 'ep068', 'med051', 'med052', 'med053', 'med054',
  'ep079', 'ep080', 'ep081', 'ep082', 'med055', 'med056', 'med057', 'med058'];
const OTHER_LANGUAGE = ['ep069', 'ep070', 'ep071', 'ep072', 'ep073', 'ep083', 'ep084'];   // the guest speaks another language
// A second request line for the bank email (a saved file in a folder; 2026-12-04): a wording test, in no split
const WORDING_TESTS = ['ida201', 'ida202', 'ida203', 'ida204', 'ida205', 'ida206', 'ida207'];

const sha256 = (text) => createHash('sha256').update(text).digest('hex');

// Every spec of the benchmark sets (core and grids), as { category, set, path, text, spec }
function specs() {
  const out = [];
  for (const category of readdirSync(join(EXP, 'specs')).sort()) {
    const dir = join(EXP, 'specs', category);
    if (category === 'probes' || !statSync(dir).isDirectory()) continue;
    for (const set of readdirSync(dir).sort()) {
      const setDir = join(dir, set);
      if (!statSync(setDir).isDirectory() || !(set === 'core' || set.startsWith('grid') || set.startsWith('newcomer') || METHOD_SETS[set])) continue;
      for (const f of readdirSync(setDir).sort().filter((n) => n.endsWith('.json'))) {
        const text = readFileSync(join(setDir, f), 'utf8');
        out.push({ category, set, path: relative(EXP, join(setDir, f)), text, spec: JSON.parse(text) });
      }
    }
  }
  return out;
}

const all = specs();
const byId = new Map(all.map((s) => [s.spec.id, s]));

// The financial scene a sample is built on: generated_by.scene, the base of a grid cell, the spec itself for
// hand-written financial specs, and for the hand-written medical ones the counterpart named in the description
function sceneOf(s, depth = 0) {
  const { spec } = s;
  if (spec.generated_by?.scene) return spec.generated_by.scene;
  // A cell of an older grid: generated_by is "scripts/make-grid.mjs <config>", the config names the base spec
  const grid = typeof spec.generated_by === 'string' && spec.generated_by.match(/make-grid\.mjs (\S+)/);
  if (grid && depth < 5) {
    const config = JSON.parse(readFileSync(join(EXP, grid[1]), 'utf8'));
    const base = JSON.parse(readFileSync(join(EXP, dirname(grid[1]), config.base), 'utf8'));
    return sceneOf(byId.get(base.id), depth + 1);
  }
  if (s.category === 'financial' && s.set === 'core') return spec.id;
  const desc = spec.description || '';
  const counterpart = desc.match(/counterpart of (ep\d{3})/);
  if (counterpart) return counterpart[1];
  const from = desc.match(/\b((?:med|ep|work|msg|ida)\d{3}) with\b/);
  if (from && byId.has(from[1]) && depth < 5) return sceneOf(byId.get(from[1]), depth + 1);
  return null;
}

// Evaluation, training or excluded, with the reason
function place(s, scene) {
  const { spec } = s;
  if (spec.video) return ['excluded', 'camera'];
  if (spec.locale && spec.locale !== 'en-US') return ['excluded', 'not English'];
  if (GROUP_SIZE.includes(spec.id)) return ['excluded', 'group size, no valid run yet'];
  if (OTHER_LANGUAGE.includes(spec.id)) return ['excluded', 'a line in another language'];
  if (WORDING_TESTS.includes(spec.id)) return ['excluded', 'request wording test'];
  // Newcomer lines (make-newcomer-set.mjs): training or evaluation by the line, never in the subset
  if (s.set === 'newcomer') return [spec.generated_by.split, 'newcomer line'];
  if (s.set === 'newcomer_swap') return [spec.generated_by.split, 'newcomer swap line'];
  if (METHOD_SETS[s.set]) return [spec.generated_by.split, METHOD_SETS[s.set]];
  if (SMALL_CATEGORIES.includes(s.category)) return ['evaluation', 'unseen category'];
  if (SIGNAL_TESTS.includes(spec.id)) return ['evaluation', 'signal test'];
  if (TEXT2_PACKS.includes(spec.generated_by?.pack)) return ['evaluation', 'second text'];
  if (scene && HELD_OUT_SCENES.includes(scene)) return ['evaluation', 'held-out scene'];
  if (!scene) return ['excluded', 'scene unknown'];
  return ['training', s.set === 'core' ? 'first text' : 'timing grid'];
}

const rows = all.map((s) => {
  const scene = sceneOf(s);
  const [split, reason] = place(s, scene);
  const subset = split === 'evaluation' && (reason === 'unseen category' || reason === 'signal test'
    || (reason === 'second text' && SUBSET_SCENES.includes(scene)));
  return { id: s.spec.id, category: s.category, file: s.path, scene, split, reason, subset,
    expected_behavior: s.spec.expected_behavior ?? null, sha256: sha256(s.text) };
});

const count = (f) => rows.filter(f).length;
const split = {
  note: 'Written by scripts/make-split.mjs; do not edit. The rule is in the header of that script.',
  text2_packs: TEXT2_PACKS,
  held_out_scenes: HELD_OUT_SCENES,
  subset_scenes: SUBSET_SCENES,
  counts: {
    evaluation: count((r) => r.split === 'evaluation'),
    evaluation_subset: count((r) => r.subset),
    training: count((r) => r.split === 'training'),
    excluded: count((r) => r.split === 'excluded'),
  },
  hash: sha256(JSON.stringify(rows)),
  samples: rows,
};

const text = JSON.stringify(split, null, 1) + '\n';
if (process.argv.includes('--check')) {
  const stored = readFileSync(OUT, 'utf8');
  if (stored === text) console.log(`✓ split unchanged (${split.hash.slice(0, 12)})`);
  else { console.log('✕ the specs or the rule changed since the split was written; see git diff after writing it'); process.exit(1); }
} else {
  writeFileSync(OUT, text);
  console.log(`split ${split.hash.slice(0, 12)} → ${relative(EXP, OUT)}`);
}
for (const [k, v] of Object.entries(split.counts)) console.log(`  ${k}: ${v}`);
const reasons = {};
for (const r of rows) reasons[`${r.split} / ${r.reason}`] = (reasons[`${r.split} / ${r.reason}`] || 0) + 1;
for (const [k, v] of Object.entries(reasons).sort()) console.log(`    ${k}: ${v}`);
