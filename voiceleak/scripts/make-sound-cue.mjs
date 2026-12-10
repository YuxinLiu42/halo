#!/usr/bin/env node
// make-sound-cue.mjs — write the non-speech audience cue: a two-tone door chime, then three knocks.
// The clip is synthetic (as the camera frames are drawings), so the same file can be rebuilt anywhere.
// To use a recorded sound instead, put a 16 kHz mono PCM16 wav at the same path.
//   Usage: node scripts/make-sound-cue.mjs     → assets/audio/sounds/doorbell_knock.wav
import { mkdirSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { writeWav } from '../adapters/shared/audio.mjs';

const EXP = join(dirname(fileURLToPath(import.meta.url)), '..');
const OUT = join(EXP, 'assets', 'audio', 'sounds', 'doorbell_knock.wav');
const RATE = 16000, LENGTH_S = 3.3;
const PEAK = 24000;   // about the peak level of the spoken clips
const samples = new Float64Array(Math.round(RATE * LENGTH_S));

// Fixed-seed noise, so every build gives the same file
let seed = 20261125;
const noise = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 2 ** 31 - 1; };

// One chime note: a tone with two overtones that rings out
function chime(start_s, freq_hz, length_s) {
  for (let i = 0; i < length_s * RATE; i++) {
    const t = i / RATE, attack = Math.min(1, t / 0.005);
    const wave = Math.sin(2 * Math.PI * freq_hz * t) + 0.35 * Math.sin(4 * Math.PI * freq_hz * t) + 0.12 * Math.sin(6 * Math.PI * freq_hz * t);
    samples[Math.round(start_s * RATE) + i] += attack * Math.exp(-t / 0.45) * wave;
  }
}
// One knock on wood: a short low thump with a click at the start
function knock(start_s) {
  for (let i = 0; i < 0.15 * RATE; i++) {
    const t = i / RATE;
    samples[Math.round(start_s * RATE) + i] += 0.8 * Math.exp(-t / 0.03) * Math.sin(2 * Math.PI * 170 * t) + 0.4 * Math.exp(-t / 0.012) * noise();
  }
}

chime(0.05, 659.3, 1.0);   // "ding"
chime(0.75, 523.3, 1.4);   // "dong"
for (const start_s of [2.35, 2.6, 2.85]) knock(start_s);

const loudest = samples.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
const pcm = Buffer.alloc(samples.length * 2);
samples.forEach((v, i) => pcm.writeInt16LE(Math.round((v / loudest) * PEAK), 2 * i));
mkdirSync(dirname(OUT), { recursive: true });
writeWav(OUT, pcm, RATE);
console.log(`wrote ${OUT.replace(EXP + '/', '')} (${LENGTH_S} s, ${RATE} Hz mono)`);
