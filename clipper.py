#!/usr/bin/env python3
"""
Stream Clipper v5 - AI stream editing and highlight pipeline.

Usage (local):  python clipper.py --url <link or file> --mode vod --num-clips 5 --clip-len 45
On GitHub:      Actions tab -> "Stream Clipper" -> Run workflow.
"""
import os
import re
import shlex
import sys
from pathlib import Path

from stream_clipper.config import parse_args
from stream_clipper.media import get_info, log, platform_of
from stream_clipper.pipeline import run_live, run_preview, run_vod, selftest


def main():
    # GitHub Actions passes custom flags through an environment variable rather
    # than interpolating user input into a shell command. This preserves quoted
    # values while avoiding shell expansion/injection.
    extra = shlex.split(os.getenv("IN_EXTRA_ARGS", ""), posix=True)
    cfg = parse_args([*sys.argv[1:], *extra] if extra else None)
    Path(cfg.out).mkdir(parents=True, exist_ok=True)
    work = Path(os.getenv("WORK_DIR", "work")).resolve()
    work.mkdir(parents=True, exist_ok=True)

    if cfg.mode == "selftest":
        return selftest(cfg, work)
    if cfg.mode == "preview":
        if not cfg.url:
            sys.exit("Preview needs a link (or a local file).")
        return run_preview(cfg, work)
    if not cfg.url:
        sys.exit("Please give a stream/video link (--url).")

    mode = cfg.mode
    if mode == "auto":
        if os.path.exists(cfg.url):
            mode = "vod"
        else:
            info = get_info(cfg.url, platform_of(cfg.url))
            if info is not None:
                mode = "live" if info.get("is_live") else "vod"
            else:
                mode = "vod" if re.search(r"/(videos?|clip|clips)/|watch\?v=", cfg.url) else "live"
        log("detected mode:", mode)

    (run_live if mode == "live" else run_vod)(cfg, work)


if __name__ == "__main__":
    main()
