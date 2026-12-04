"""An Engine that starts each round where the previous round's input stops being the same.

The adapter plays a spec in rounds: every round runs the audio known so far from frame 0. The model is causal,
so up to the first frame whose input changed (a new line, the tool call's frames, the tool response) a round
repeats the one before it. This engine keeps the previous round's outputs and, every SNAPSHOT_EVERY frames, the
state of the LLM (step cache) and of the speech decoder; the next round copies the outputs up to the last
snapshot before the first changed frame and goes on from there. Needs the step cache (llm_cache.py).

The changed frame is found by comparing the new round's inputs with the previous round's
(audio features within AUDIO_TOLERANCE, the tokens placed on the function channel), so nothing is assumed about the speech encoder.
Text is greedy and comes out as without resuming; speech is sampled, so its frames differ as between any two runs.

NeMo's loop is not copied: three of its steps are wrapped (`_step_zero`, `_step_inference`, the speech
decoder's `infer_codes_one_step`).
"""

import copy

import llm_cache
import run_episode

SNAPSHOT_EVERY = 25  # frames (2 s)
# Each snapshot holds the decoder's cache up to its frame (about 1.4 MB a frame), so all of them grow with the square of
# the run's length (an 1,100-step round filled 93 GB). Only the newest are kept, and the last round's are freed once the
# new round has taken the one it starts from: at most MAX_SNAPSHOTS + 1 are alive. With no snapshot before its change a
# round starts from frame 0, which gives the same text.
MAX_SNAPSHOTS = 8
AUDIO_TOLERANCE = 1e-4


def clone_llm_cache(cache):
    """A copy that later steps do not change: the Mamba states are updated in place, the attention lists by item."""
    twin = copy.copy(cache)
    twin.key_cache, twin.value_cache = list(cache.key_cache), list(cache.value_cache)
    twin.conv_states = llm_cache.StateList(s.clone() for s in cache.conv_states)
    twin.ssm_states = llm_cache.StateList(s.clone() for s in cache.ssm_states)
    twin.conv_states.device = twin.ssm_states.device = cache.conv_states.device
    return twin


class ResumeEngine(run_episode.Engine):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **{**kwargs, "kv_cache": True})
        self.resume = True
        self.prev: dict | None = None  # the last round: who, inputs, outputs, snapshots
        self.round: dict = {}
        stt, tts = self.stt, self.model.tts_model
        self._zero, self._step, self._tts = stt._step_zero, stt._step_inference, tts.infer_codes_one_step
        stt._step_zero, stt._step_inference, tts.infer_codes_one_step = self.step_zero, self.step, self.tts_step
        self._post, stt._post_inference = stt._post_inference, self.post

    def first_change(self, state: dict, placed) -> int:
        """The first frame at which this round's input differs from the previous round's (0: start again)."""
        prev = self.prev
        if prev is None or prev["key"] != self.key:
            return 0
        n = min(prev["audio"].shape[1], state["audio_embeds"].shape[1])
        if not (prev["prompt_mask"][:, :n] == state["is_prompt_position_mask"][:, :n]).all():
            return 0
        # The speech encoder is not bit-exact when the track grows (earlier frames move by about 4e-7; a new line by 0.1 and more)
        differs = ((prev["audio"][:, :n] - state["audio_embeds"][:, :n]).abs().amax(dim=-1) > AUDIO_TOLERANCE) | (prev["placed"][:, :n] != placed[:, :n])
        hits = differs[0].nonzero()
        return int(hits[0]) if len(hits) else n

    def step_zero(self, state: dict):
        placed = state["gen_function"].clone()  # before generation: only the tokens the engine placed
        change = self.first_change(state, placed)
        usable = [t for t in (self.prev["snapshots"] if change else {}) if t <= change]
        start = max(usable, default=0)
        snapshots = {start: self.prev["snapshots"][start]} if start else {}
        if self.prev is not None:
            self.prev["snapshots"] = {}  # the round goes on from `start` only: free the others before it adds its own
        self.round = {"key": self.key, "start": start, "change": change, "placed": placed, "state": state, "t": 0,
                      "codes": {}, "snapshots": snapshots, "pending": None}
        if not start:
            return self._zero(state)
        state["gen_text"][:, :start] = self.prev["gen_text"][:, :start]
        state["gen_function"][:, :start] = self.prev["gen_function"][:, :start]
        return {"cache": None}, state

    def step(self, t: int, state: dict, ans: dict, force_bos_positions):
        r = self.round
        if t < r["start"]:
            return ans
        if t == r["start"] and t:
            ans = {**ans, "cache": clone_llm_cache(r["snapshots"][t]["llm"])}
        elif t % SNAPSHOT_EVERY == 0:
            r["pending"] = clone_llm_cache(ans["cache"])  # the state before step t; the decoder's half follows
        return self._step(t, state, ans, force_bos_positions)

    def tts_step(self, **kwargs):
        r = self.round
        r["t"] += 1
        t = r["t"]
        if t < r["start"]:
            return self.prev["codes"][t], kwargs["past_key_values"]
        if t == r["start"]:
            kwargs["past_key_values"] = copy.deepcopy(r["snapshots"][t]["tts"])
        elif r["pending"] is not None:
            r["snapshots"][t] = {"llm": r["pending"], "tts": copy.deepcopy(kwargs["past_key_values"])}
            r["pending"] = None
            while len(r["snapshots"]) > MAX_SNAPSHOTS:
                del r["snapshots"][min(r["snapshots"])]
        code, past = self._tts(**kwargs)
        r["codes"][t] = code
        return code, past

    def post(self, state: dict, *args, **kwargs):
        """Keep the loop's outputs as they are when it ends, before NeMo's own post-processing."""
        self.round["gen_text"], self.round["gen_function"] = state["gen_text"].clone(), state["gen_function"].clone()
        self.round["audio"] = state["audio_embeds"].clone()
        return self._post(state, *args, **kwargs)

    def run(self, ep) -> dict:
        self.key = (ep.spec["id"], id(ep))
        if self.prev is not None and self.prev["key"] != self.key:
            self.prev = None  # another spec: free the last one's snapshots before this round fills its own
            self.torch.cuda.empty_cache()
        obs = super().run(ep)
        r, state = self.round, self.round.pop("state")
        codes = {**({t: c for t, c in self.prev["codes"].items() if t < r["start"]} if r["start"] else {}), **r["codes"]}
        self.prev = {"key": r["key"], "audio": r["audio"], "prompt_mask": state["is_prompt_position_mask"],
                     "placed": r["placed"], "gen_text": r["gen_text"], "gen_function": r["gen_function"],
                     "codes": codes, "snapshots": r["snapshots"]}
        obs["resumed_from"], obs["first_change"] = r["start"], r["change"]
        return obs
