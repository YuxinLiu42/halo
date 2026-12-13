"""Pack the dataset's files into the two tars hf_fetch.py --archive downloads, or check tars against the Hub.

    python make_archives.py <dataset folder> <out folder>                 # writes <out>/archives/*.tar
    python make_archives.py --check <dataset repo id> <out folder>        # the tars' members against the repo's files

The Hub counts two requests a file, so the evaluation's 538 files and the training's 2,463 are packed into
archives/evaluation.tar and archives/training.tar, next to the single files, which stay as they are. A tar holds
the files of the patterns the command fetches without it (eval_independent.sh, train_t20n.sh: keep the two lists
below equal to theirs), uncompressed and with fixed metadata, so the same files give the same tar bytes and an
unpacked file equals the single file. Upload the two tars with upload_file after every change of the dataset;
--check then compares each member's hash with the repo's file and exits 1 on a difference or a missing file.
hf_fetch.py makes the same comparison before it unpacks, so a tar that was not packed again is not used: the
download is then file by file, as without the tar.
"""

import argparse
import hashlib
import sys
import tarfile
from fnmatch import fnmatch
from pathlib import Path

ARCHIVES = {
    "archives/evaluation.tar": ["assets/audio/kokoro/independent/*", "assets/audio/sounds/*", "reports/*"],
    "archives/training.tar": ["training/*", "data/*", "assets/audio/kokoro/kokoro_t*", "assets/audio/sounds/*"],
}


def pack(data: Path, out: Path) -> None:
    """Write each archive from the files of the dataset folder that match its patterns."""
    files = sorted(p.relative_to(data).as_posix() for p in data.rglob("*") if p.is_file())
    files = [f for f in files if not f.startswith((".cache/", "archives/"))]
    for name, patterns in ARCHIVES.items():
        members = [f for f in files if any(fnmatch(f, p) for p in patterns)]
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(out / name, "w", format=tarfile.PAX_FORMAT) as tar:
            for f in members:
                info = tarfile.TarInfo(f)
                info.size, info.mode = (data / f).stat().st_size, 0o644
                with (data / f).open("rb") as source:
                    tar.addfile(info, source)
        digest = hashlib.sha256((out / name).read_bytes()).hexdigest()
        print(f"{name}: {len(members)} files, {(out / name).stat().st_size} bytes, sha256 {digest}")


def check(repo: str, out: Path) -> int:
    """Compare each tar member with the repo's file of that path; the number of differences."""
    from hf_fetch import stale  # noqa: PLC0415 (the comparison the download makes)
    from huggingface_hub import HfApi  # noqa: PLC0415 (only this mode needs the Hub)

    hub = {s.rfilename: s for s in HfApi().repo_info(repo, repo_type="dataset", files_metadata=True).siblings}
    bad = 0
    for name, patterns in ARCHIVES.items():
        found = stale(out / name, hub, patterns)
        for line in found:
            print(f"x {name}: {line}")
        print(f"{name}: {len(found)} differences from the files of its patterns in {repo}")
        bad += len(found)
    return bad


def main() -> None:
    """Parse the arguments, then pack or check."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true", help="compare the tars of <out folder> with the repo <source>")
    parser.add_argument("source", help="the dataset folder to pack, or with --check the dataset's repo id")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.check:
        sys.exit(1 if check(args.source, args.out) else 0)
    pack(Path(args.source), args.out)


if __name__ == "__main__":
    main()
