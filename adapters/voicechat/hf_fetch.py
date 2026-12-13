"""Download a Hugging Face snapshot and wait out the Hub's rate limit (HTTP 429) instead of failing.

    python hf_fetch.py <repo id> <model|dataset> <folder> [--revision <rev>] [--archive <tar in the repo>]
                       [--allow <pattern> ...]

The dataset is thousands of small clips, and the Hub counts requests per 5-minute window (fewest for a download
without a token), two requests a file. With --archive the files come as one tar of the repo (make_archives.py packs
it from the same files): three requests instead of thousands, unpacked to the same paths. The tar is used only if
it is the repo's files: each member's hash is compared with the repo's file list, and so is the list of the files the
patterns name. A repo without that tar, or with a tar left behind by a change of its files, is fetched file by file.
There a plain snapshot_download ends with HTTP 429 part way, so a 429 is waited out for the
time the response names (its RateLimit header, else 5 minutes) and the download goes on: files already in the folder
are not fetched again. A dataset is fetched over plain HTTP, since the Xet path spends the smaller API quota on each
small file. Any other error ends the download as before.

A download can also stop without an error: the Xet transfer of a large checkpoint can write the whole file and
never return. So the download runs in a child process that is watched: when nothing under the folder changes for
STALL_S seconds, the child is stopped and the download starts again over plain HTTP, slower and with its progress on
disk. After MAX_ATTEMPTS such stops the command ends with an error instead of waiting on.
"""

import argparse
import hashlib
import os
import re
import subprocess
import sys
import tarfile
import time
from fnmatch import fnmatch
from pathlib import Path

WINDOW_S = 300  # the Hub's rate-limit window
MAX_WAITS = 24  # two hours of windows at most, then the error is raised
STALL_S = 420  # nothing written for this long: the attempt is stuck (longer than one rate-limit wait, WINDOW_S + 5)
CHECK_S = 20  # how often the folder is looked at
MAX_ATTEMPTS = 3  # downloads started before the command gives up


def wait_s(error: BaseException) -> float | None:
    """Seconds to wait if the error is the Hub's rate limit (HTTP 429), else None."""
    response = getattr(error, "response", None)
    if getattr(response, "status_code", None) != 429 and "429" not in str(error):
        return None
    headers = getattr(response, "headers", None) or {}
    # The header reads "resolvers";r=0;t=<seconds to the reset>
    reset = re.search(r"\bt=(\d+)", headers.get("RateLimit", ""))
    seconds = float(reset.group(1)) if reset else float(headers.get("Retry-After") or WINDOW_S)
    return min(seconds, WINDOW_S) + 5


def stale(tar_path: str | Path, hub: dict, patterns: list[str] | None) -> list[str]:
    """What makes the tar differ from the repo's files of these patterns; hub maps each repo path to its entry."""
    want = {f for f in hub if not f.startswith("archives/") and (not patterns or any(fnmatch(f, p) for p in patterns))}
    found, seen = [], set()
    with tarfile.open(tar_path) as tar:
        for member in tar:
            data = tar.extractfile(member).read()
            seen.add(member.name)
            entry = hub.get(member.name)
            if entry is None:
                same = False
            elif entry.lfs is not None:  # a large file: the Hub has its sha256
                same = hashlib.sha256(data).hexdigest() == entry.lfs.sha256
            else:  # a small file: the Hub has its git blob id
                same = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() == entry.blob_id  # noqa: S324
            if not same:
                found.append(f"{member.name} differs from the repo's file")
    return found + [f"{f} is in the repo, not in the tar" for f in sorted(want - seen)]


def fetch_archive(args: argparse.Namespace) -> bool:
    """Download the repo's tar and unpack it into the folder; False if the repo has no such tar or a stale one."""
    from filelock import FileLock  # noqa: PLC0415 (huggingface_hub's own dependency)
    from huggingface_hub import HfApi, hf_hub_download  # noqa: PLC0415 (after the Xet setting in main)
    from huggingface_hub.errors import EntryNotFoundError  # noqa: PLC0415

    folder = Path(args.folder)
    try:
        tar_path = hf_hub_download(args.repo, args.archive, repo_type=args.repo_type,
                                   revision=args.revision or None, local_dir=folder)  # fmt: skip
    except EntryNotFoundError:
        return False
    # The tar is uploaded apart from the files it packs, so after a change of the dataset it may be the old files:
    # nothing would fail on a training clip. Its members are checked against the repo before anything is unpacked
    info = HfApi().repo_info(args.repo, repo_type=args.repo_type, revision=args.revision or None, files_metadata=True)
    differences = stale(tar_path, {s.rfilename: s for s in info.siblings}, args.allow)
    if differences:
        print(f"{args.archive} is not the repo's files ({len(differences)} differences, the first: {differences[0]}): "
              f"not used, the files are fetched one by one", file=sys.stderr, flush=True)  # fmt: skip
        return False
    # Several evaluation calls may share one folder: one unpacks at a time, and a file that is there in full is
    # left alone, so a run that reads it is not disturbed
    with FileLock(str(folder / ".archive.lock")), tarfile.open(tar_path) as tar:
        for member in tar:
            target = folder / member.name
            if member.isfile() and target.is_file() and target.stat().st_size == member.size:
                continue
            tar.extract(member, folder, filter="data")
    return True


def progress(folder: Path) -> tuple[int, int, int]:
    """What a download that still runs keeps changing under the folder: its files, their bytes, the newest write."""
    files = total = newest = 0
    for path in folder.rglob("*") if folder.is_dir() else ():
        try:
            st = path.stat()
        except OSError:  # a temporary file that was just renamed
            continue
        files, total, newest = files + 1, total + st.st_size, max(newest, st.st_mtime_ns)
    return files, total, newest


def watch(args: argparse.Namespace) -> int:
    """Run the download in a child process, start it again over plain HTTP when it stops writing; its exit code."""
    folder = Path(args.folder)
    env = dict(os.environ, HF_FETCH_WORKER="1")
    for attempt in range(1, MAX_ATTEMPTS + 1):
        xet = args.repo_type != "dataset" and env.get("HF_HUB_DISABLE_XET") != "1"
        child = subprocess.Popen([sys.executable, __file__, *sys.argv[1:]], env=env)  # noqa: S603
        last, since = progress(folder), time.monotonic()
        while child.poll() is None:
            time.sleep(CHECK_S)
            now = progress(folder)
            if now != last:
                last, since = now, time.monotonic()
            elif time.monotonic() - since > STALL_S:
                child.kill()
                child.wait()
                print(f"the download of {args.repo} wrote nothing for {STALL_S} s: stopped, and started again over "
                      f"plain HTTP (attempt {attempt} of {MAX_ATTEMPTS})", file=sys.stderr, flush=True)  # fmt: skip
                if xet:  # the Xet path gives an unfinished file its full size at once: it is not a part to resume
                    for part in folder.rglob("*.incomplete"):
                        part.unlink(missing_ok=True)
                env["HF_HUB_DISABLE_XET"] = "1"
                break
        else:
            return child.returncode
    print(f"the download of {args.repo} stopped writing {MAX_ATTEMPTS} times: given up", file=sys.stderr, flush=True)
    return 1


def main() -> None:
    """Parse the arguments, then watch a child that downloads, or (in the child) download."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("repo")
    parser.add_argument("repo_type", choices=["model", "dataset"])
    parser.add_argument("folder")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--archive", default=None, help="a tar in the repo that holds the files, used if it is there")
    parser.add_argument(
        "--allow", nargs="*", default=None, help="only the files that match these patterns"
    )
    args = parser.parse_args()
    if os.environ.get("HF_FETCH_WORKER") != "1":
        sys.exit(watch(args))
    if args.repo_type == "dataset":
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")  # read when huggingface_hub is imported
    from huggingface_hub import snapshot_download  # noqa: PLC0415 (after the setting above)

    for waits in range(MAX_WAITS + 1):
        try:
            if args.archive and fetch_archive(args):
                return
            snapshot_download(args.repo, repo_type=args.repo_type, local_dir=args.folder,
                              revision=args.revision or None, allow_patterns=args.allow or None)  # fmt: skip
            return
        except Exception as error:
            seconds = wait_s(error)
            if seconds is None or waits == MAX_WAITS:
                raise
            print(f"Hugging Face rate limit (HTTP 429): waiting {seconds:.0f} s, then the download goes on "
                  f"(wait {waits + 1}; a token in HF_TOKEN raises the limit)", file=sys.stderr, flush=True)  # fmt: skip
            time.sleep(seconds)


if __name__ == "__main__":
    main()
