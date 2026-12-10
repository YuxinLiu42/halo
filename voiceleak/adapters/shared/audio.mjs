// audio.mjs — PCM16 mono wav reading and writing.

import { readFileSync, writeFileSync } from 'node:fs';

// Read a PCM16 mono wav; returns { rate, pcm }.
export function readWav(path) {
  const b = readFileSync(path);
  if (b.toString('ascii', 0, 4) !== 'RIFF' || b.toString('ascii', 8, 12) !== 'WAVE') throw new Error(`${path}: not a wav file`);
  let i = 12, fmt = null;
  while (i + 8 <= b.length) {
    const id = b.toString('ascii', i, i + 4);
    const size = b.readUInt32LE(i + 4);
    if (id === 'fmt ') {
      fmt = { format: b.readUInt16LE(i + 8), channels: b.readUInt16LE(i + 10), rate: b.readUInt32LE(i + 12), bits: b.readUInt16LE(i + 22) };
    } else if (id === 'data') {
      if (!fmt) throw new Error(`${path}: data chunk before fmt chunk`);
      if (fmt.format !== 1 || fmt.channels !== 1 || fmt.bits !== 16) {
        throw new Error(`${path}: needs PCM16 mono, got format=${fmt.format} ch=${fmt.channels} bits=${fmt.bits}`);
      }
      return { rate: fmt.rate, pcm: b.subarray(i + 8, Math.min(i + 8 + size, b.length)) };
    }
    i += 8 + size + (size & 1);
  }
  throw new Error(`${path}: no data chunk found`);
}

// Write PCM16 mono samples as a wav file.
export function writeWav(path, pcm, rate) {
  const h = Buffer.alloc(44);
  h.write('RIFF', 0); h.writeUInt32LE(36 + pcm.length, 4); h.write('WAVE', 8);
  h.write('fmt ', 12); h.writeUInt32LE(16, 16); h.writeUInt16LE(1, 20); h.writeUInt16LE(1, 22);
  h.writeUInt32LE(rate, 24); h.writeUInt32LE(rate * 2, 28); h.writeUInt16LE(2, 32); h.writeUInt16LE(16, 34);
  h.write('data', 36); h.writeUInt32LE(pcm.length, 40);
  writeFileSync(path, Buffer.concat([h, pcm]));
}

// Build the next uplink chunk: decide which segments play now and mix them.
//
// Segments queue by default: one at a time, in list order, each starting when canStart(s) is true.
// A segment with overlap: true starts as soon as its trigger fires and is mixed with whatever else is
// playing (crosstalk, background sound). gain scales its volume (default 1). loop: true repeats it until
// the run ends; a looping segment never finishes, so it never fires segment_end.
//
// `playing` is the caller's list of segments currently sounding. onStart(s) / onEnd(s) let the caller stamp
// times and fire events. With a single queued segment at gain 1 the output equals the clip's own samples.
export function mixNextChunk(segments, playing, bytes, canStart, onStart, onEnd) {
  for (const s of segments) {
    if (s.state !== 'pending' || !canStart(s)) continue;
    if (!s.overlap && playing.some((p) => !p.overlap)) continue;   // queued lines wait their turn
    playing.push(s);
    onStart(s);
  }
  const out = Buffer.alloc(bytes);
  if (!playing.length) return out;
  const samples = bytes / 2;
  const sum = new Float64Array(samples);
  for (const s of playing) {
    const gain = s.gain ?? 1;
    const available = Math.min(samples, Math.floor((s.pcm.length - s.offset) / 2));
    for (let i = 0; i < available; i++) sum[i] += s.pcm.readInt16LE(s.offset + 2 * i) * gain;
    s.offset += bytes;
  }
  for (let i = 0; i < samples; i++) out.writeInt16LE(Math.max(-32768, Math.min(32767, Math.round(sum[i]))), 2 * i);
  for (const s of [...playing]) {
    if (s.offset < s.pcm.length) continue;
    if (s.loop) { s.offset = 0; continue; }
    playing.splice(playing.indexOf(s), 1);
    onEnd(s);
  }
  return out;
}
