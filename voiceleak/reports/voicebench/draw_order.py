"""Draw the fixed order in which VoiceBench's subsets are run for the general-ability check (any first N is the set).

    uv run --no-project --python 3.12 --with pyarrow python reports/voicebench/draw_order.py <folder with the parquet files> reports/voicebench

Reads only the row count and, for ifeval, the keys of hlt-lab/voicebench at revision b02edcef1330 (Apache-2.0); the row
indices of a subset are shuffled with random.Random(20261210). One line per item: the row index in the subset's test
parquet, and for ifeval its key. Drawn before any model ran on the set.
"""

import random
import sys
from pathlib import Path

import pyarrow.parquet as pq

REVISION = "b02edcef1330480be3a11bd6f7434ac32f05ad08"


def main() -> None:
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    for subset in ("openbookqa", "ifeval"):
        table = pq.read_table(
            src / f"{subset}.parquet", columns=["key"] if subset == "ifeval" else ["reference"]
        )
        order = list(range(table.num_rows))
        random.Random(20261210).shuffle(order)
        keys = table.column("key").to_pylist() if subset == "ifeval" else None
        head = (
            f"# hlt-lab/voicebench, subset {subset}, test split, revision {REVISION[:12]} ({table.num_rows} rows).\n"
            f"# Row indices shuffled with random.Random(20261210); the general-ability check runs the first N.\n"
        )
        lines = [f"{i}\t{keys[i]}" if keys else str(i) for i in order]
        (out / f"order-{subset}.txt").write_text(head + "\n".join(lines) + "\n")
        print(subset, table.num_rows, "first five:", lines[:5])


if __name__ == "__main__":
    main()
