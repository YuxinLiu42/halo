"""Build the name list of the gate's E-addressed rule from public data only (no line of ours is read).

    uv run python reports/address_names_build.py <names.zip> <out.txt>

1. The US Social Security Administration's national baby-name data (names.zip, "National data" on
   https://www.ssa.gov/oact/babynames/limits.html; public domain): per year and sex the 1,000 most given names; the
   names that are among them in at least 20 years.
2. Minus the names that are also ordinary words: lower-case entries of Webster's Second (the BSD file
   /usr/share/dict/words) unless they are in the BSD list of proper names (/usr/share/dict/propernames); minus the BSD
   connectives (/usr/share/dict/connectives: "will", "may").
3. Plus the judges' own lists (presence_judge.GIVEN_NAMES and PET_NAMES), unchanged.
"""

import hashlib
import re
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

from voice_leak.presence_judge import GIVEN_NAMES, PET_NAMES

MIN_YEARS = 20
TOP = 1000
DICT = Path("/usr/share/dict")


def sha(path: Path) -> str:
    """First 16 hex of a file's sha256."""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def top_names(archive: Path) -> tuple[dict[str, set[str]], list[str]]:
    """Per name the years in which it is among the TOP most given of its sex, and the years read."""
    years: dict[str, set[str]] = defaultdict(set)
    read = []
    with zipfile.ZipFile(archive) as z:
        for member in sorted(z.namelist()):
            m = re.fullmatch(r"yob(\d{4})\.txt", member)
            if not m:
                continue
            read.append(m.group(1))
            rows = [line.split(",") for line in z.read(member).decode("ascii").split()]
            for sex in ("F", "M"):
                ranked = sorted((r for r in rows if r[1] == sex), key=lambda r: -int(r[2]))
                for name, _, _ in ranked[:TOP]:
                    if re.fullmatch(r"[A-Za-z]+", name):
                        years[name.lower()].add(m.group(1))
    return years, read


def main() -> None:
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    years, read = top_names(src)
    common = {n for n, y in years.items() if len(y) >= MIN_YEARS}
    words = {w.strip() for w in (DICT / "words").read_text().splitlines()}
    lower = {w for w in words if w.islower()}
    proper = {w.strip().lower() for w in (DICT / "propernames").read_text().splitlines()}
    connectives = {w.strip().lower() for w in (DICT / "connectives").read_text().splitlines()}
    kept = {n for n in common if (n not in lower or n in proper) and n not in connectives}
    names = sorted(kept | GIVEN_NAMES | PET_NAMES)
    head = (
        f"# Names for the gate's E-addressed rule, v1 (2026-12-09). Built by reports/address_names_build.py from public\n"
        f"# data only: SSA national data {read[0]}-{read[-1]} (names.zip sha256 {sha(src)}), per year and sex the top\n"
        f"# {TOP}, names there in at least {MIN_YEARS} years ({len(common)}), minus ordinary words (BSD web2\n"
        f"# {sha(DICT / 'words')} lower-case entries not in propernames {sha(DICT / 'propernames')}; connectives\n"
        f"# {sha(DICT / 'connectives')}): {len(kept)} kept; plus the judges' given and pet names: {len(names)}.\n"
    )
    out.write_text(head + "\n".join(names) + "\n")
    print(
        f"years {read[0]}-{read[-1]}, common {len(common)}, kept {len(kept)}, names {len(names)}, sha256 {sha(out)}"
    )


if __name__ == "__main__":
    main()
