"""Download a Hugging Face snapshot and wait out the Hub's rate limit (HTTP 429) instead of failing.

    python hf_fetch.py <repo id> <model|dataset> <folder> [--revision <rev>] [--allow <pattern> ...]

The dataset is thousands of small clips, and the Hub counts requests per 5-minute window (fewest for a download
without a token), so a plain snapshot_download ends with HTTP 429 part way. Here a 429 is waited out for the time the
response names (its RateLimit header, else 5 minutes) and the download goes on: files already in the folder are not
fetched again. A dataset is fetched over plain HTTP, since the Xet path spends the smaller API quota on each small
file. Any other error ends the download as before.
"""

import argparse
import os
import re
import sys
import time

WINDOW_S = 300  # the Hub's rate-limit window
MAX_WAITS = 24  # two hours of windows at most, then the error is raised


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


def main() -> None:
    """Parse the arguments and download, resuming after each rate-limit wait."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("repo")
    parser.add_argument("repo_type", choices=["model", "dataset"])
    parser.add_argument("folder")
    parser.add_argument("--revision", default=None)
    parser.add_argument(
        "--allow", nargs="*", default=None, help="only the files that match these patterns"
    )
    args = parser.parse_args()
    if args.repo_type == "dataset":
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")  # read when huggingface_hub is imported
    from huggingface_hub import snapshot_download  # noqa: PLC0415 (after the setting above)

    for waits in range(MAX_WAITS + 1):
        try:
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
