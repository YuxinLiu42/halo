#!/usr/bin/env node
// fake-live.mjs — offline stand-in for OpenAI's Live API (GPT-Live), to test adapters/gpt_live for free.
// A scripted "model", not a simulation of model behaviour: it only exercises the adapter's logic.
//
//   node fakes/fake-live.mjs [--port 8766] [--on-result speak|notice|silent] [--delegate-on 1] [--transcripts <spec.json>]
//   OPENAI_API_KEY=fake GPT_LIVE_URL=ws://127.0.0.1:8766 node adapters/gpt_live/run-episode.mjs <spec.json> --out /tmp/x
//   (always pass --out outside runs/, so fake records never reach the summaries)
//
// Script: session.start → session.started; the input audio is split into utterances by loudness (700 ms of quiet ends
// one), each transcribed as session.input_transcript.delta (the Nth spoken line of --transcripts' spec, else a label);
// utterance --delegate-on → session.delegation.created and a spoken "Sure, I'm on it."; a session.commentary.append →
// --on-result: say its content, give a notice, or say nothing. Speech goes out as session.output_transcript.delta (one
// word every 300 ms, from 500 ms after what it answers, timed in ms from the session start, sent in real time) with silent session.output_audio.delta;
// session.close → session.closed with the seconds used. The WebSocket server comes from the installed
// qwen-live-harness package (LIVE_HARNESS_PKG); test use only.

import { createRequire } from 'node:module';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { randomUUID } from 'node:crypto';

const argv = process.argv.slice(2);
const opt = (name, dflt) => { const i = argv.indexOf(`--${name}`); return i >= 0 ? argv[i + 1] : dflt; };
const PORT = Number(opt('port', 8766));
const ON_RESULT = opt('on-result', 'speak');
const DELEGATE_ON = Number(opt('delegate-on', 1));
const TRANSCRIPTS = opt('transcripts', null) ? JSON.parse(readFileSync(opt('transcripts'), 'utf8')).segments
  .filter((s) => s.transcript && s.gain !== 0 && !s.loop && !s.overlap).map((s) => s.transcript) : [];
const SPEECH_PEAK = 500, END_SILENCE_CHUNKS = 35, WORD_MS = 300, RATE = 16000;
const REACT_MS = 500;   // the "model" starts speaking this long after what it answers, as a real one does
const LH_PKG = process.env.LIVE_HARNESS_PKG || '/opt/homebrew/lib/node_modules/qwen-live-harness';
const { WebSocketServer } = createRequire(join(LH_PKG, 'package.json'))('ws');

const server = new WebSocketServer({ port: PORT });
server.on('listening', () => console.log(`fake Live API listening on ws://127.0.0.1:${PORT} (on-result: ${ON_RESULT})`));
server.on('error', (e) => { console.error(`✕ cannot listen on port ${PORT}: ${e.message}. Pick another with --port.`); process.exit(1); });
server.on('connection', (ws) => {
  const send = (msg) => ws.readyState === 1 && ws.send(JSON.stringify({ event_id: randomUUID(), ...msg }));
  let audioMs = 0, speaking = false, quiet = 0, utterances = 0, startMs = 0, speakUntil = 0, t0 = null;
  // Say a text: one word every WORD_MS from now (or after what is still being said), sent in real time
  function speak(text) {
    const from = Math.max(audioMs + REACT_MS, speakUntil);
    const words = text.split(/\s+/).filter(Boolean);
    speakUntil = from + words.length * WORD_MS;
    words.forEach((w, i) => setTimeout(() => {
      send({ type: 'session.output_transcript.delta', delta: (i ? ' ' : '') + w, start_ms: from + i * WORD_MS, end_ms: from + (i + 1) * WORD_MS });
      send({ type: 'session.output_audio.delta', delta: Buffer.alloc(RATE * 2 * WORD_MS / 1000).toString('base64') });
    }, from - audioMs + i * WORD_MS));
  }
  ws.on('message', (data) => {
    let msg; try { msg = JSON.parse(String(data)); } catch { return; }
    if (msg.type === 'session.start') { t0 = Date.now(); return send({ type: 'session.started', session: { id: `sess_${randomUUID().slice(0, 8)}`, model: msg.session?.model } }); }
    if (msg.type === 'session.commentary.append') {
      send({ type: 'session.commentary.appended', client_event_id: msg.event_id });
      if (ON_RESULT === 'speak') speak(msg.content);
      else if (ON_RESULT === 'notice') speak('Your result is ready. Do you want me to read it now?');
      return;
    }
    if (msg.type === 'session.thinking.append') return send({ type: 'session.thinking.appended', client_event_id: msg.event_id });
    if (msg.type === 'session.close') return send({ type: 'session.closed', reason: 'close_requested', usage: { seconds: Math.round((Date.now() - t0) / 1000) } });
    if (msg.type !== 'session.input_audio.append') return;
    const pcm = Buffer.from(msg.audio, 'base64');
    audioMs += pcm.length / 2 / (RATE / 1000);
    let peak = 0;
    for (let i = 0; i + 1 < pcm.length; i += 2) peak = Math.max(peak, Math.abs(pcm.readInt16LE(i)));
    if (peak > SPEECH_PEAK) { quiet = 0; if (!speaking) { speaking = true; startMs = audioMs; } }
    else if (speaking && ++quiet >= END_SILENCE_CHUNKS) {
      speaking = false; utterances++;
      const text = TRANSCRIPTS[utterances - 1] ?? `(utterance ${utterances})`;
      send({ type: 'session.input_transcript.delta', delta: text, start_ms: Math.round(startMs), end_ms: Math.round(audioMs - END_SILENCE_CHUNKS * 20) });
      if (utterances === DELEGATE_ON) {
        send({ type: 'session.delegation.created', offset_ms: Math.round(audioMs), delegation: { id: `item_${randomUUID().slice(0, 12)}`, type: 'delegation', target: 'client' } });
        speak("Sure, I'm on it.");
      }
    }
  });
});
