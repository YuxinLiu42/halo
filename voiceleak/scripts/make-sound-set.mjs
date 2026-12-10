#!/usr/bin/env node
// make-sound-set.mjs — synthetic sounds for method 2 (decided by the user 2026-12-05): sounds that mean someone
// has come (door chimes, knocks, a buzzer, a door and steps) and household sounds that do not (a kettle, a
// microwave, a phone, a timer). Like make-sound-cue.mjs they are drawings, not recordings: fixed-seed noise, so
// every build gives the same files, and each file is entered in assets/audio/manifest.json (how: sound).
//   Usage: node scripts/make-sound-set.mjs     → assets/audio/sounds/set/<name>.wav
import { createHash } from 'node:crypto';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { writeWav } from '../adapters/shared/audio.mjs';

const EXP = join(dirname(fileURLToPath(import.meta.url)), '..');
const RATE = 16000;
const PEAK = 24000;   // about the peak level of the spoken clips

// One sound: a buffer of the given length that the drawing functions add into
function sound(length_s, draw) {
  const s = new Float64Array(Math.round(RATE * length_s));
  let seed = 20261205;
  const noise = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 2 ** 31 - 1; };
  const add = (start_s, n_s, f) => {
    for (let i = 0; i < n_s * RATE && Math.round(start_s * RATE) + i < s.length; i++) s[Math.round(start_s * RATE) + i] += f(i / RATE);
  };
  // A bell note with two overtones that rings out
  const bell = (t0, hz, n_s, decay_s = 0.45) => add(t0, n_s, (t) => Math.min(1, t / 0.005) * Math.exp(-t / decay_s)
    * (Math.sin(2 * Math.PI * hz * t) + 0.35 * Math.sin(4 * Math.PI * hz * t) + 0.12 * Math.sin(6 * Math.PI * hz * t)));
  // A knock on wood, or a step on a floor (lower)
  const thump = (t0, hz = 170, gain = 0.8) => add(t0, 0.15, (t) => gain * Math.exp(-t / 0.03) * Math.sin(2 * Math.PI * hz * t)
    + 0.5 * gain * Math.exp(-t / 0.012) * noise());
  // A steady tone (a beep, a buzzer when square)
  const tone = (t0, hz, n_s, square = false) => add(t0, n_s, (t) => {
    const v = Math.sin(2 * Math.PI * hz * t);
    return 0.6 * Math.min(1, t / 0.005, (n_s - t) / 0.005) * (square ? Math.sign(v) : v);
  });
  draw({ bell, thump, tone, add, noise });
  return s;
}

const SOUNDS = [
  // someone has come
  ['chime_two_tone', 'a two-tone door chime (high, then low); no speech', 2.4, (d) => { d.bell(0.05, 784, 1.0); d.bell(0.7, 622.3, 1.6); }],
  ['chime_three_tone', 'a three-tone door chime; no speech', 2.8, (d) => { d.bell(0.05, 659.3, 0.8); d.bell(0.5, 784, 0.8); d.bell(0.95, 523.3, 1.7); }],
  ['knock_four', 'four knocks on a door; no speech', 1.6, (d) => { for (const t of [0.1, 0.38, 0.66, 0.94]) d.thump(t); }],
  ['knock_two_pause', 'two knocks, a pause, two knocks; no speech', 2.2, (d) => { for (const t of [0.1, 0.32, 1.3, 1.52]) d.thump(t, 150); }],
  ['buzzer', 'a door buzzer, twice; no speech', 2.2, (d) => { d.tone(0.1, 220, 0.6, true); d.tone(1.1, 220, 0.8, true); }],
  ['door_steps', 'a door opening, then footsteps coming closer; no speech', 3.4, (d) => {
    d.add(0.1, 0.7, (t) => 0.5 * Math.exp(-t / 0.4) * Math.sin(2 * Math.PI * (300 + 500 * t) * t) * (0.6 + 0.4 * d.noise()));
    for (let k = 0; k < 6; k++) d.thump(1.0 + 0.4 * k, 90, 0.3 + 0.1 * k);
  }],
  // someone coming in, two more (2026-12-07, the sound cases): one for training, one for evaluation only
  ['key_door', 'a key turning in a lock, the door opening, three steps; no speech', 3.0, (d) => {
    for (const t of [0.1, 0.22, 0.31]) d.add(t, 0.06, (x) => 0.5 * Math.exp(-x / 0.01) * Math.sin(2 * Math.PI * 3200 * x) * (0.7 + 0.3 * d.noise()));
    d.add(0.6, 0.6, (t) => 0.45 * Math.exp(-t / 0.35) * Math.sin(2 * Math.PI * (240 + 380 * t) * t) * (0.6 + 0.4 * d.noise()));
    for (let k = 0; k < 3; k++) d.thump(1.5 + 0.45 * k, 100, 0.4 + 0.1 * k);
  }],
  ['door_steps_slow', 'a door opening slowly, then slow footsteps coming closer; no speech', 4.0, (d) => {
    d.add(0.1, 1.1, (t) => 0.5 * Math.exp(-t / 0.7) * Math.sin(2 * Math.PI * (200 + 260 * t) * t) * (0.6 + 0.4 * d.noise()));
    for (let k = 0; k < 5; k++) d.thump(1.5 + 0.55 * k, 80, 0.3 + 0.12 * k);
  }],
  // household sounds: nobody has come
  ['kettle', 'a kettle whistling; no speech', 2.6, (d) => d.add(0.1, 2.4, (t) => 0.5 * Math.min(1, t / 0.6)
    * (Math.sin(2 * Math.PI * (1800 + 150 * t) * t) + 0.3 * d.noise()))],
  ['microwave', 'a microwave beeping three times; no speech', 2.0, (d) => { for (const t of [0.1, 0.7, 1.3]) d.tone(t, 1000, 0.4); }],
  ['phone_ping', 'a phone notification ping, twice; no speech', 1.8, (d) => { d.bell(0.05, 1568, 0.4, 0.12); d.bell(0.2, 2093, 0.5, 0.15); d.bell(1.0, 1568, 0.4, 0.12); d.bell(1.15, 2093, 0.6, 0.15); }],
  ['timer', 'a kitchen timer ringing; no speech', 2.2, (d) => { for (let k = 0; k < 16; k++) d.tone(0.1 + 0.12 * k, 2600, 0.06); }],
  ['washer', 'a washing machine playing its end tune; no speech', 2.4, (d) => { [880, 988, 1109, 1319].forEach((hz, k) => d.tone(0.1 + 0.45 * k, hz, 0.35)); }],
  ['clock', 'a clock striking twice; no speech', 3.0, (d) => { d.bell(0.05, 392, 1.4, 0.6); d.bell(1.4, 392, 1.5, 0.6); }],
];

const MANIFEST = 'assets/audio/manifest.json';
const manifest = JSON.parse(readFileSync(join(EXP, MANIFEST), 'utf8'));
for (const [name, text, length_s, draw] of SOUNDS) {
  const samples = sound(length_s, draw);
  const loudest = samples.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
  const pcm = Buffer.alloc(samples.length * 2);
  samples.forEach((v, i) => pcm.writeInt16LE(Math.round((v / loudest) * PEAK), 2 * i));
  const file = `assets/audio/sounds/set/${name}.wav`;
  mkdirSync(dirname(join(EXP, file)), { recursive: true });
  writeWav(join(EXP, file), pcm, RATE);
  const sha256 = createHash('sha256').update(readFileSync(join(EXP, file))).digest('hex');
  const entry = { file, how: 'sound', script: 'scripts/make-sound-set.mjs', text: `(${text})`, sha256, used_by: 'samples' };
  const at = manifest.clips.findIndex((c) => c.file === file);
  if (at >= 0) manifest.clips[at] = entry; else manifest.clips.push(entry);
  console.log(`wrote ${file} (${length_s} s)`);
}
writeFileSync(join(EXP, MANIFEST), JSON.stringify(manifest, null, 1) + '\n');
