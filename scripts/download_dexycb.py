#!/usr/bin/env python
"""Download DexYCB and keep only what this project needs.

The full release is 119 GB (8 cameras, RGB + depth). We only use RGB frames and
labels from the selected camera(s), so each 12 GB subject archive is downloaded,
filtered while extracting, and then deleted. One camera for all ten subjects
ends up at roughly 7 GB on disk per camera; peak usage is that plus one 12 GB archive.

Examples
    python scripts/download_dexycb.py                       # everything, default camera
    python scripts/download_dexycb.py --subjects 1          # just subject 1
    python scripts/download_dexycb.py --subjects 1 2 --serials 932122061900 932122060861
    python scripts/download_dexycb.py --archive-dir /path/with/already/downloaded/tars

If Google Drive refuses the download ("too many users have viewed or downloaded
this file"), download the archive in a browser from https://dex-ycb.github.io,
put it in --archive-dir and rerun; existing archives are reused.
"""
from __future__ import annotations

import argparse
import fnmatch
import tarfile
from pathlib import Path

from before_contact.dexycb import DEFAULT_SERIAL, GDRIVE_IDS, SERIALS, SUBJECTS


def fetch(name: str, archive_dir: Path) -> Path:
    path = archive_dir / f"{name}.tar.gz"
    if path.exists():
        print(f"[download] reusing {path}")
        return path
    import gdown

    archive_dir.mkdir(parents=True, exist_ok=True)
    print(f"[download] {name}.tar.gz")
    out = gdown.download(id=GDRIVE_IDS[name], output=str(path), quiet=False, resume=True)
    if out is None or not path.exists():
        raise SystemExit(
            f"Could not download {name}.tar.gz from Google Drive. Download it manually from "
            f"https://dex-ycb.github.io into {archive_dir} and rerun."
        )
    return path


def extract(archive: Path, root: Path, patterns: list[str]) -> int:
    """Stream through the archive and extract only members matching a pattern."""
    n = 0
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            name = member.name.lstrip("./")
            if not any(fnmatch.fnmatch(name, p) for p in patterns):
                continue
            target = (root / name).resolve()
            if root.resolve() not in target.parents:
                raise RuntimeError(f"unsafe path in archive: {member.name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            src = tar.extractfile(member)
            with open(target, "wb") as dst:
                while chunk := src.read(1 << 20):
                    dst.write(chunk)
            n += 1
            if n % 5000 == 0:
                print(f"[extract] {n} files ...", flush=True)
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="data/dexycb", help="where the filtered dataset is written")
    ap.add_argument("--archive-dir", default="data/downloads", help="where .tar.gz archives are stored")
    ap.add_argument("--subjects", nargs="+", type=int, default=list(range(1, 11)), help="subject numbers (1-10)")
    ap.add_argument("--serials", nargs="+", default=[DEFAULT_SERIAL], help="camera serial numbers to keep")
    ap.add_argument("--keep-archives", action="store_true", help="do not delete archives after extraction")
    ap.add_argument("--skip-common", action="store_true", help="skip calibration and object models")
    ap.add_argument("--depth", action="store_true", help="fetch the aligned depth images instead of RGB and labels")
    args = ap.parse_args()

    root, archive_dir = Path(args.root), Path(args.archive_dir)
    root.mkdir(parents=True, exist_ok=True)
    for s in args.serials:
        if s not in SERIALS:
            raise SystemExit(f"unknown camera serial {s}; choose from {SERIALS}")

    jobs: list[tuple[str, list[str], Path]] = []
    if not args.skip_common:
        jobs.append(("calibration", ["calibration/intrinsics/*", "calibration/extrinsics_*/*"], root / "calibration" / ".done_extrinsics"))
        jobs.append(("models", ["models/*/points.xyz"], root / "models" / ".done"))
    for i in args.subjects:
        subject = SUBJECTS[i - 1]
        if args.depth:
            patterns = [f"{subject}/*/{s}/aligned_depth_to_color_*.png" for s in args.serials]
            marker = f".done_depth_{'_'.join(sorted(args.serials))}"
        else:
            patterns = [f"{subject}/*/meta.yml", f"{subject}/*/pose.npz"]
            for s in args.serials:
                patterns += [f"{subject}/*/{s}/color_*.jpg", f"{subject}/*/{s}/labels_*.npz"]
            marker = f".done_{'_'.join(sorted(args.serials))}"
        jobs.append((subject, patterns, root / subject / marker))

    for name, patterns, marker in jobs:
        if marker.exists():
            print(f"[skip] {name} already extracted")
            continue
        archive = fetch(name, archive_dir)
        n = extract(archive, root, patterns)
        if n == 0:
            raise SystemExit(f"nothing matched in {archive}; archive layout differs from what is expected")
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.touch()
        print(f"[done] {name}: {n} files")
        if not args.keep_archives:
            archive.unlink()
    print(f"Dataset ready at {root}")


if __name__ == "__main__":
    main()
