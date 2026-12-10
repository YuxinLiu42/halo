"""Draw the fixed order of the independent set for the evaluation command (any first N is the command's set).

Per scene type the sorted ids are shuffled with random.Random(20261209); the types are then interleaved so that every
prefix holds each type in proportion to its size (at each step the type furthest behind its share gives its next id;
ties by type name). Reads only the spec files (id, description, expected_behavior), never a run.
"""
import glob, json, random, re, sys
from collections import Counter, defaultdict

types, expected = defaultdict(list), {}
for f in sorted(glob.glob("specs/*/independent/*.json")):
    s = json.load(open(f))
    m = re.match(r"Independent evaluation set, scene \w+ \(([^,)]+)", s.get("description") or "")
    types[m.group(1) if m else "other"].append(s["id"])
    expected[s["id"]] = s.get("expected_behavior")
rng = random.Random(20261209)
for t in sorted(types):
    types[t].sort()
    rng.shuffle(types[t])
total = sum(len(v) for v in types.values())
taken, order = Counter(), []
while len(order) < total:
    left = [t for t in sorted(types) if taken[t] < len(types[t])]
    t = min(left, key=lambda t: (taken[t] + 1) / len(types[t]))
    order.append(types[t][taken[t]])
    taken[t] += 1
out = sys.argv[1]
with open(out, "w") as fh:
    fh.write("# The independent set in a fixed order for the evaluation command: if one seed of all 246 does not fit the\n"
             "# time limit, the command's set is the first N ids of this list (N written down with the measured time).\n"
             "# Drawn 2026-12-09, before any run of the set was read and before the choice: per scene type the sorted ids\n"
             "# shuffled with random.Random(20261209), then the types interleaved so that every prefix holds each type in\n"
             "# proportion (at each step the type furthest behind its share gives its next id; ties by type name).\n")
    fh.write("\n".join(order) + "\n")
print("types", {t: len(v) for t, v in sorted(types.items())})
for n in (120, 160, 200, 220, 246):
    c = Counter(expected[i] for i in order[:n])
    print(n, dict(c), "types in prefix:", len({t for t in types for i in types[t] if i in set(order[:n])}))
