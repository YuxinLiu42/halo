#!/usr/bin/env node
// render-clips.mjs — rebuild the macOS clips from assets/audio/manifest.json, so the dataset can be released
// without audio (layer 1 of the voice plan, docs/TODO.md section 4a).
//   node scripts/render-clips.mjs --verify           # any OS: the clips of this checkout match the manifest
//   node scripts/render-clips.mjs --check            # render every clip into a temp folder, compare with the repo
//   node scripts/render-clips.mjs --out <dir>        # render the clips under <dir>/assets/audio/...
//   node scripts/render-clips.mjs --check --only en  # only the clips whose path contains "en/"
//
// Each manifest entry names a clip, its sha256, and how it is made:
//   "say":   macOS `say -v <voice> "<text>"`, then `afconvert -f WAVE -d LEI16@16000 -c 1` (byte for byte the
//            clip in the repository on the macOS version that made it; --check says whether this one does;
//            "exact": false marks the few that already differ slightly on the machine that made the manifest)
//   "kokoro": made by scripts/kokoro-clips.py (Kokoro-82M); not rebuilt here
//   "sound": a synthetic sound built by a script of this repository (`script`)
//   "edit":  a clip made from other clips (`from`), described in `edit`; not rebuilt here
// macOS only (`say`, `afconvert`).

import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const EXP = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const argv = process.argv.slice(2);
const opt = (name) => { const i = argv.indexOf(`--${name}`); return i >= 0 ? argv[i + 1] : null; };
const CHECK = argv.includes('--check');
const OUT = opt('out');
const ONLY = opt('only');
const say = (...a) => process.stdout.write(`${a.join(' ')}\n`);

const manifest = JSON.parse(readFileSync(join(EXP, 'assets/audio/manifest.json'), 'utf8'));
const sha256 = (p) => createHash('sha256').update(readFileSync(p)).digest('hex');

// --verify: compare the clips in this checkout with the manifest (any OS; renders nothing)
if (argv.includes('--verify')) {
  let ok = 0;
  const bad = [];
  for (const entry of manifest.clips) {
    const p = join(EXP, entry.file);
    if (existsSync(p) && sha256(p) === entry.sha256) ok++;
    else bad.push(entry.file);
  }
  for (const f of bad) say(`✕ ${f}: missing or not the manifest's file`);
  say(`${ok} of ${manifest.clips.length} clips match the manifest`);
  process.exit(bad.length ? 1 : 0);
}

if (!CHECK && !OUT) {
  say('usage: node scripts/render-clips.mjs --verify | --check | --out <dir> [--only <text in path>]');
  process.exit(2);
}
if (process.platform !== 'darwin') {
  say('✕ macOS only: the clips are rendered with `say` and `afconvert`.');
  process.exit(2);
}

const tmp = mkdtempSync(join(tmpdir(), 'render-clips-'));
const root = OUT ? resolve(OUT) : tmp;

// Render one "say" clip to dest
function renderSay(entry, dest) {
  const aiff = join(tmp, 'clip.aiff');
  execFileSync('say', ['-v', entry.voice, '-o', aiff, entry.text]);
  mkdirSync(dirname(dest), { recursive: true });
  execFileSync('afconvert', ['-f', 'WAVE', '-d', 'LEI16@16000', '-c', '1', aiff, dest]);
}

let same = 0, differ = 0, skipped = 0, known = 0;
for (const entry of manifest.clips) {
  if (ONLY && !entry.file.includes(ONLY)) continue;
  if (entry.how !== 'say') { skipped++; continue; }
  const dest = join(root, entry.file);
  try {
    renderSay(entry, dest);
  } catch (err) {
    say(`✕ ${entry.file}: ${err.message.split('\n')[0]}`);
    differ++;
    continue;
  }
  if (sha256(dest) === entry.sha256) same++;
  else if (entry.exact === false) { known++; say(`~ ${entry.file}: ${entry.note}`); }
  else { differ++; say(`≠ ${entry.file} (voice ${entry.voice})`); }
}
say(`${same} rendered byte for byte, ${known} known to differ slightly, ${differ} differ or failed, `
  + `${skipped} not "say" clips (see the manifest)`);
for (const entry of manifest.clips.filter((e) => e.how !== 'say' && (!ONLY || e.file.includes(ONLY)))) {
  say(`  ${entry.how}: ${entry.file}${entry.script ? ` (${entry.script})` : ''}${entry.edit ? ` (${entry.edit})` : ''}`);
}
if (OUT) say(`→ ${root}`);
rmSync(tmp, { recursive: true, force: true });
if (existsSync(root) && !OUT) rmSync(root, { recursive: true, force: true });
process.exit(differ ? 1 : 0);
