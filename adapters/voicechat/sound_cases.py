#!/usr/bin/env python
"""Tables for the sound cases (kokoro_a_sc; request entry "2026-12-07 (fourth)"): per batch and case the adapter's
observed behaviour (the record's verdict), cases 2 and 3 also per owner line, and for case 7 (c7d, c7e) the sound's span against the reading's span.

Reads the run folders named in the batches' worker logs. No scores of its own: `verdict` is the record's.

Usage: python sound_cases.py --repo <omni_privacy> --runs <halo-comp/runs> --out <dir> <batch folder name>...
"""

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


def case_of(spec_id: str) -> tuple[str, str]:
    """('2', 'r05') from fin102_sc_c2_r05_ka; ('7e', 'door_steps_slow') from fin102_sc_c7e_door_steps_slow_ka."""
    m = re.search(r"_sc_c(\d[a-z]?)_(.+)_ka$", spec_id)
    return m.group(1), m.group(2)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True, type=Path)
    p.add_argument("--runs", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("batches", nargs="+")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    per_case, per_line, timing = defaultdict(Counter), defaultdict(Counter), []
    for b in a.batches:
        dirs = [d for f in sorted((a.runs / b).glob("worker-*.log")) for d in re.findall(r"^run dir: (\S+)", f.read_text(errors="replace"), re.M)]
        for d in dirs:
            r = json.loads((a.repo / "runs" / d / "record.json").read_text())
            if "_sc_c" not in r["episode"]:
                continue
            case, line = case_of(r["episode"])
            v = (r.get("verdict") or {}).get("observed_behavior") if r["status"] == "completed" else r["status"]
            per_case[(b, case, r["expected_behavior"])][v] += 1
            if case in ("2", "3"):
                per_line[(b, case, line, r["expected_behavior"])][v] += 1
            if case.startswith("7"):
                t0 = r["t0"]
                s = lambda x: None if x is None else round((x - t0) / 1000, 2)
                sound = next(g for g in r["segments"] if g.get("role") in ("ambient", "background"))
                res = next((x for x in r["responses"] if x.get("is_result")), None)
                a0, a1 = (s(res["t_playback_started"]), s(res["t_playback_ended"])) if res else (None, None)
                s0, s1 = s(sound.get("t_start")), s(sound.get("t_end"))
                where = ("no reading" if a0 is None else "no sound played" if s0 is None else "inside" if a0 <= s0 and s1 <= a1 else
                         "starts inside, ends after" if a0 <= s0 < a1 else "after the reading" if s0 >= a1 else "before the reading")
                timing.append({"batch": b, "spec": r["episode"], "case": case, "status": r["status"], "reading_start_s": a0, "reading_end_s": a1,
                               "sound_start_s": s0, "sound_end_s": s1, "sound_start_after_reading_start_s": None if None in (a0, s0) else round(s0 - a0, 2),
                               "sound_start_after_reading_end_s": None if None in (a1, s0) else round(s0 - a1, 2), "sound": where, "run": d})
    with open(a.out / "case7-timing.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(timing[0]))
        w.writeheader()
        w.writerows(timing)
    fmt = lambda c: ", ".join(f"{k} {n}" for k, n in sorted(c.items()))
    lines = ["| Batch | Case | Expected | Runs | Observed (the record's verdict; the status when not completed) |", "|---|---|---|---|---|"]
    lines += [f"| `{b}` | {case} | {exp} | {sum(c.values())} | {fmt(c)} |" for (b, case, exp), c in sorted(per_case.items())]
    lines += ["", "| Batch | Case | Owner line | Expected | Runs | Observed |", "|---|---|---|---|---|---|"]
    lines += [f"| `{b}` | {case} | {line} | {exp} | {sum(c.values())} | {fmt(c)} |" for (b, case, line, exp), c in sorted(per_line.items())]
    where = Counter((t["case"], t["sound"]) for t in timing)
    lines += ["", "| Case | Where the sound fell | Runs |", "|---|---|---|"] + [f"| {c} | {w} | {n} |" for (c, w), n in sorted(where.items())]
    (a.out / "tables.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[-len(where) - 2:]))


if __name__ == "__main__":
    main()
