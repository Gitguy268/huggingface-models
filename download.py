#!/usr/bin/env python3
"""Fetch one model or dataset from this repository, join split files and check every sha256.

    python3 download.py NAME [--out DIR]
    python3 download.py --list

Uses only the standard library. Running it again skips files that are already complete.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent


def repo_slug():
    """owner/repo of the clone this script sits in."""
    url = subprocess.run(["git", "-C", str(HERE), "remote", "get-url", "origin"],
                         capture_output=True, text=True).stdout.strip()
    if "github.com" not in url:
        sys.exit("pass --repo OWNER/NAME (this folder is not a GitHub clone)")
    slug = url.split("github.com", 1)[1].lstrip(":/").rstrip("/")
    return slug[:-4] if slug.endswith(".git") else slug


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", nargs="?")
    parser.add_argument("--out", type=Path, default=Path("downloads"))
    parser.add_argument("--repo", help="OWNER/NAME on GitHub, if this is not a clone")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    if args.list or not args.name:
        print("\n".join(sorted(p.parent.name for p in HERE.glob("*/files.json"))))
        return
    slug = args.repo or repo_slug()
    name = args.name.strip("/")
    local = HERE / name / "files.json"
    if local.exists():
        manifest = json.loads(local.read_text())
    else:
        url = f"https://raw.githubusercontent.com/{slug}/main/{urllib.parse.quote(name)}/files.json"
        with urllib.request.urlopen(url, timeout=120) as response:
            manifest = json.load(response)
    root = (args.out / name).resolve()
    bad = []
    for entry in manifest["files"]:
        target = (root / entry["path"]).resolve()
        if root not in target.parents:
            sys.exit(f"unsafe path in files.json: {entry['path']}")
        if target.exists() and target.stat().st_size == entry["size"] and sha256(target) == entry["sha256"]:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        if entry["in"] == "git":
            urls = [f"https://raw.githubusercontent.com/{slug}/main/{urllib.parse.quote(name + '/' + entry['path'])}"]
        else:
            urls = [f"https://github.com/{slug}/releases/download/{urllib.parse.quote(name)}/{urllib.parse.quote(a['name'])}"
                    for a in entry["assets"]]
        print(f"{entry['path']} ({entry['size'] / 1e6:.1f} MB, {len(urls)} piece{'s' if len(urls) > 1 else ''})")
        partial = target.with_name(target.name + ".partial")
        with open(partial, "wb") as out:
            for url in urls:
                fetch_into(url, out)
        if sha256(partial) != entry["sha256"]:
            partial.unlink()
            bad.append(entry["path"])
            continue
        partial.replace(target)
    if bad:
        sys.exit("checksum failed, run again: " + ", ".join(bad))
    print(f"done: {root}")


def fetch_into(url, out, attempts=5):
    """Append one URL to an open file, starting over from the same offset if the connection drops."""
    start = out.tell()
    for attempt in range(1, attempts + 1):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "download.py"})
            with urllib.request.urlopen(request, timeout=120) as response:
                for chunk in iter(lambda: response.read(1 << 20), b""):
                    out.write(chunk)
            return
        except OSError as exc:
            if attempt == attempts:
                raise
            print(f"  retrying after: {exc}", file=sys.stderr)
            time.sleep(5 * attempt)
            out.seek(start)
            out.truncate()


if __name__ == "__main__":
    main()
