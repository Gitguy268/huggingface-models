#!/usr/bin/env python3
"""Mirror the public Hugging Face models and datasets of one account to GitHub and ModelScope.

    python mirror.py inventory                 take (or refresh) the snapshot of the Hub
    python mirror.py run [--only NAME ...]     copy everything that is not done yet
    python mirror.py status
    python mirror.py finalize                  write the READMEs and push them

State lives in state.json next to this file, so the run can be stopped and started at any time.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("MIRROR_ROOT", "/Volumes/hfmirror"))
os.environ.setdefault("HF_XET_CACHE", str(ROOT / "xet"))  # keep chunk cache off the system disk

import requests
from huggingface_hub import HfApi, snapshot_download

HF_USER = "Lucasgitguy-co"
GH_OWNER = "Gitguy268"
GH_REPO = {"model": "huggingface-models", "dataset": "huggingface-datasets"}
MS_ENDPOINT = "https://www.modelscope.ai"

INVENTORY = HERE / "inventory.json"
STATE = HERE / "state.json"
TRACKERS = HERE / "trackers"
WORK = ROOT / "work"
CLONES = ROOT / "git"

PART_SIZE = 1_900_000_000          # GitHub release files must stay under 2 GiB
GIT_LIMIT = 50_000_000             # bigger files go to a release instead of git
WEIGHTS = re.compile(r"\.(safetensors|gguf|bin|pt|pth|onnx|npz|npy|ckpt|msgpack|h5|cact|tflite|data|onnx_data)$"
                     r"|onnx[^/]*_data$")
JUNK = re.compile(r"(^|/)(\.gitattributes|\.DS_Store)$|(^|/)__pycache__/|\.pyc$")  # never mirrored
SKIP = [".gitattributes", "*/.gitattributes", ".DS_Store", "*/.DS_Store", "*.pyc", "*__pycache__/*"]
TRAILER = "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"

lock = threading.Lock()


def log(*parts):
    print(time.strftime("%H:%M:%S"), *parts, flush=True)


def load(path, default):
    return json.loads(path.read_text()) if path.exists() else default


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False))
    os.replace(tmp, path)


state = load(STATE, {})


def record(key, **values):
    with lock:
        state.setdefault(key, {}).update(values)
        save(STATE, state)


def retry(what, fn, attempts=8):
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Fatal:
            raise
        except Exception as exc:  # network drops, 5xx, rate limits
            if attempt == attempts:
                raise
            wait = getattr(exc, "wait", None) or min(30 * attempt, 300)
            log(f"retry {attempt}/{attempts - 1} {what} in {wait}s: {type(exc).__name__}: {str(exc)[:200]}")
            time.sleep(wait)


class Fatal(Exception):
    """Stops the whole run: needs a person."""


# ---------------------------------------------------------------- Hugging Face

def inventory():
    api = HfApi(token=False)  # anonymous: only public repos can ever be mirrored
    repos = []
    for kind, lister, info in (("dataset", api.list_datasets, api.dataset_info),
                               ("model", api.list_models, api.model_info)):
        for item in lister(author=HF_USER):
            data = retry(item.id, lambda: info(item.id, files_metadata=True))
            if data.private or data.gated:
                continue
            card = data.card_data.to_dict() if data.card_data else {}
            files = [{"path": s.rfilename, "size": s.size or 0, "blob": s.blob_id,
                      "lfs": s.lfs.sha256 if s.lfs else None}
                     for s in data.siblings if not JUNK.search(s.rfilename)]
            lower = [f["path"].lower() for f in files]
            assert len(lower) == len(set(lower)), f"{item.id}: file names differ only by case"
            repos.append({"kind": kind, "name": item.id.split("/")[1], "id": item.id, "revision": data.sha,
                          "license": card.get("license"), "license_name": card.get("license_name"),
                          "base_model": card.get("base_model"), "pipeline": card.get("pipeline_tag"),
                          "size": sum(f["size"] for f in files), "files": files})
    repos.sort(key=lambda r: (r["kind"] != "dataset", r["size"]))
    save(INVENTORY, repos)
    for kind in ("dataset", "model"):
        chosen = [r for r in repos if r["kind"] == kind]
        log(f"{len(chosen)} {kind}s, {sum(r['size'] for r in chosen) / 1e9:.1f} GB")


def hashes(path, size):
    """sha256 of the file, its git blob id, and size/sha256 of each release-sized part."""
    whole, blob = hashlib.sha256(), hashlib.sha1(f"blob {size}\0".encode())
    parts, part, filled = [], hashlib.sha256(), 0
    with open(path, "rb") as fh:
        while chunk := fh.read(min(8 << 20, PART_SIZE - filled)):
            whole.update(chunk)
            blob.update(chunk)
            part.update(chunk)
            filled += len(chunk)
            if filled == PART_SIZE:
                parts.append((filled, part.hexdigest()))
                part, filled = hashlib.sha256(), 0
    if filled or not parts:
        parts.append((filled, part.hexdigest()))
    return whole.hexdigest(), blob.hexdigest(), parts


def download(repo):
    folder = WORK / repo["kind"] / repo["name"]
    retry(f"download {repo['name']}", lambda: snapshot_download(
        repo["id"], repo_type=repo["kind"], revision=repo["revision"], local_dir=folder, token=False,
        ignore_patterns=SKIP, max_workers=4))
    files = []
    for f in repo["files"]:
        path = folder / f["path"]
        size = path.stat().st_size
        sha, blob, parts = hashes(path, size)
        good = size == f["size"] and (sha == f["lfs"] if f["lfs"] else blob == f["blob"])
        if not good:
            path.unlink()
            raise RuntimeError(f"{repo['name']}/{f['path']} does not match the Hub, will download again")
        files.append({"path": f["path"], "size": size, "sha256": sha, "parts": parts})
    log(f"{repo['name']}: {len(files)} files match Hugging Face")
    return folder, files


# ---------------------------------------------------------------- GitHub

def gh_token():
    return subprocess.run(["gh", "auth", "token"], capture_output=True, text=True, check=True).stdout.strip()


class RateLimited(RuntimeError):
    def __init__(self, wait, message):
        super().__init__(message)
        self.wait = wait


def github(method, url, ok=(200, 201, 204), **kwargs):
    if not url.startswith("https://"):
        url = "https://api.github.com" + url
    headers = {"Authorization": f"Bearer {gh_token()}", "Accept": "application/vnd.github+json",
               "User-Agent": "hf-mirror", **kwargs.pop("headers", {})}
    response = requests.request(method, url, headers=headers, timeout=(30, 900), **kwargs)
    if response.status_code in (403, 429) and ("rate limit" in response.text.lower() or "retry-after" in response.headers):
        reset = response.headers.get("x-ratelimit-reset")
        wait = int(response.headers.get("retry-after") or 0) or (
            max(60, int(reset) - int(time.time())) if response.headers.get("x-ratelimit-remaining") == "0" else 120)
        raise RateLimited(wait, f"GitHub rate limit, waiting {wait}s")
    if response.status_code not in ok:
        raise RuntimeError(f"GitHub {method} {url} -> {response.status_code}: {response.text[:300]}")
    return response


def git(repo_dir, *args, check=True):
    command = ["git", "-C", str(repo_dir), "-c", "credential.helper=",
               "-c", "credential.helper=!gh auth git-credential",
               "-c", "http.version=HTTP/1.1", "-c", "http.postBuffer=524288000", *args]
    result = subprocess.run(command, capture_output=True, text=True, timeout=3600)
    if check and result.returncode:
        raise RuntimeError(f"git {args[0]}: {result.stderr.strip()[-1500:]}")
    return result


def clone(kind):
    """Create the GitHub repo on first use and keep a clone on the disk image."""
    name = GH_REPO[kind]
    path = CLONES / name
    if (path / ".git").exists():
        return path
    if github("GET", f"/repos/{GH_OWNER}/{name}", ok=(200, 404)).status_code == 404:
        github("POST", "/user/repos", json={
            "name": name, "has_wiki": False, "has_projects": False,
            "description": f"All of my Hugging Face {kind}s in one place, with checksums and a download script"})
        log(f"created github.com/{GH_OWNER}/{name}")
    CLONES.mkdir(parents=True, exist_ok=True)
    git(CLONES, "clone", f"https://github.com/{GH_OWNER}/{name}.git", str(path))
    git(path, "config", "core.autocrlf", "false")
    if git(path, "rev-parse", "HEAD", check=False).returncode:  # empty repo: releases need a commit
        git(path, "checkout", "-q", "-B", "main")
        (path / "README.md").write_text(f"# {name}\n\nThe copy is in progress.\n")
        shutil.copy(HERE / "download.py", path / "download.py")
        commit_and_push(path, ["README.md", "download.py"], "Start the mirror")
    return path


def commit_and_push(path, what, message):
    git(path, "add", "-f", "-A", "--", *what)
    if git(path, "diff", "--cached", "--quiet", check=False).returncode:
        git(path, "commit", "-q", "-m", f"{message}\n\n{TRAILER}")

    def push():
        result = git(path, "push", "-u", "origin", "HEAD:main", check=False)
        if result.returncode:
            if re.search(r"GH013|secret|push protection", result.stderr, re.I):
                raise Fatal(f"GitHub push protection blocked {path.name}. It is not bypassed.\n{result.stderr}")
            git(path, "pull", "--rebase", "origin", "main", check=False)
            raise RuntimeError(result.stderr.strip()[-600:])
        git(path, "fetch", "-q", "origin")
        if git(path, "rev-parse", "HEAD").stdout != git(path, "rev-parse", "origin/main").stdout:
            raise RuntimeError("push reported success but origin/main differs")

    retry(f"push {path.name}", push)


class Slice:
    """A read-only window on a file, so parts are uploaded without writing them to disk."""

    def __init__(self, path, offset, length):
        self.fh = open(path, "rb")
        self.fh.seek(offset)
        self.left = self.length = length

    def __len__(self):
        return self.length

    def read(self, size=-1):
        size = self.left if size is None or size < 0 else min(size, self.left)
        data = self.fh.read(size)
        self.left -= len(data)
        return data


def asset_name(path, taken):
    name = re.sub(r"[^A-Za-z0-9._+-]", ".", path.replace("/", "__"))
    if name.startswith("."):
        name = "dot" + name
    while name.lower() in taken:
        name = "x-" + name
    taken.add(name.lower())
    return name


def plan_files(repo, files):
    """Decide for every file whether it lives in git or in release assets."""
    taken, planned = set(), []
    for f in files:
        release = f["size"] > 0 and (f["size"] > GIT_LIMIT or (repo["kind"] == "model" and bool(WEIGHTS.search(f["path"]))))
        entry = {"path": f["path"], "size": f["size"], "sha256": f["sha256"], "in": "release" if release else "git"}
        if release:
            name = asset_name(f["path"], taken)
            split = len(f["parts"]) > 1
            entry["assets"] = [{"name": f"{name}.part{i:02d}" if split else name, "size": size, "sha256": sha}
                               for i, (size, sha) in enumerate(f["parts"])]
        planned.append(entry)
    return planned


def release_assets(repo_name, release_id):
    found, page = {}, 1
    while True:
        batch = github("GET", f"/repos/{GH_OWNER}/{repo_name}/releases/{release_id}/assets?per_page=100&page={page}").json()
        found.update({a["name"]: a for a in batch})
        if len(batch) < 100:
            return found
        page += 1


def matches(asset, want):
    digest = asset.get("digest")
    return (asset["state"] == "uploaded" and asset["size"] == want["size"]
            and (not digest or digest == "sha256:" + want["sha256"]))


def to_github(repo, folder, files):
    kind, name = repo["kind"], repo["name"]
    gh_repo = GH_REPO[kind]
    with lock_git:
        path = retry("clone", lambda: clone(kind))
    planned = plan_files(repo, files)
    target = path / name
    if target.exists():
        shutil.rmtree(target)
    for entry in planned:
        if entry["in"] == "git":
            (target / entry["path"]).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(folder / entry["path"], target / entry["path"])
    target.mkdir(parents=True, exist_ok=True)
    save(target / "files.json", {"name": name, "type": kind, "source": f"https://huggingface.co/{'datasets/' if kind == 'dataset' else ''}{repo['id']}",
                                 "revision": repo["revision"], "license": repo["license_name"] or repo["license"],
                                 "files": planned})
    with lock_git:
        commit_and_push(path, [name], f"Add {name}")

    wanted = [(entry, i, asset) for entry in planned if entry["in"] == "release" for i, asset in enumerate(entry["assets"])]
    if wanted:
        def get_release():
            found = github("GET", f"/repos/{GH_OWNER}/{gh_repo}/releases/tags/{name}", ok=(200, 404))
            if found.status_code == 200:
                return found.json()
            source = f"https://huggingface.co/{'datasets/' if kind == 'dataset' else ''}{repo['id']}"
            body = (f"Large files of `{name}`, copied from {source} at `{repo['revision'][:12]}`.\n\n"
                    f"Licence: {repo['license_name'] or repo['license'] or 'not stated'}. "
                    f"Card and checksums: [`{name}/`](https://github.com/{GH_OWNER}/{gh_repo}/tree/main/{name}).\n\n"
                    f"Files over 1.9 GB are split into parts. `python3 download.py {name}` fetches, joins and checks them.")
            return github("POST", f"/repos/{GH_OWNER}/{gh_repo}/releases",
                          json={"tag_name": name, "name": name, "body": body, "make_latest": "false"}).json()

        release = retry(f"release {name}", get_release)
        upload_url = release["upload_url"].split("{")[0]

        def send(item):
            entry, index, want = item

            def attempt():
                current = release_assets(gh_repo, release["id"]).get(want["name"])
                if current:
                    if matches(current, want):
                        return
                    github("DELETE", f"/repos/{GH_OWNER}/{gh_repo}/releases/assets/{current['id']}")
                started = time.time()
                body = Slice(folder / entry["path"], index * PART_SIZE, want["size"])
                try:
                    github("POST", upload_url, params={"name": want["name"]}, data=body,
                           headers={"Content-Type": "application/octet-stream"})
                finally:
                    body.fh.close()
                log(f"GitHub {name}: {want['name']} {want['size'] / 1e6:.0f} MB in {time.time() - started:.0f}s")

            retry(f"asset {name}/{want['name']}", attempt)

        with ThreadPoolExecutor(3) as pool:
            list(pool.map(send, wanted))

        remote = retry("list assets", lambda: release_assets(gh_repo, release["id"]))
        wrong = [w["name"] for _, _, w in wanted if w["name"] not in remote or not matches(remote[w["name"]], w)]
        if wrong:
            raise RuntimeError(f"release assets wrong or missing: {wrong[:5]}")

    record(f"{kind}/{name}", github=repo["revision"], assets=len(wanted))
    log(f"GitHub done: {name}")


lock_git = threading.Lock()


# ---------------------------------------------------------------- ModelScope

def modelscope():
    """(api, username) once the user has run `ms-hub login`, else None."""
    from modelscope_hub import HubApi
    try:
        api = HubApi(endpoint=MS_ENDPOINT)
        return api, api.whoami().username
    except Exception as exc:
        log(f"ModelScope not available: {type(exc).__name__}: {str(exc)[:160]}")
        return None


def ms_create(api, repo_id, repo):
    if api.repo_exists(repo_id, repo["kind"]):
        return
    license_id = repo["license"] if repo["license"] not in (None, "other") else None
    try:
        api.create_repo(repo_id, repo["kind"], visibility="public", license=license_id)
    except Exception as exc:
        if api.repo_exists(repo_id, repo["kind"]):
            return
        if license_id is None:
            raise
        log(f"ModelScope refused licence {license_id!r} for {repo['name']} ({exc}), creating without it")
        api.create_repo(repo_id, repo["kind"], visibility="public")
    log(f"ModelScope created {repo_id}")


def to_modelscope(repo, folder, files, client):
    api, user = client
    kind, name = repo["kind"], repo["name"]
    repo_id = f"{user}/{name}"
    retry(f"ModelScope create {name}", lambda: ms_create(api, repo_id, repo), attempts=4)
    TRACKERS.mkdir(exist_ok=True)
    source = f"huggingface.co/{repo['id']}"
    retry(f"ModelScope upload {name}", lambda: api.upload_folder(
        repo_id, kind, folder, commit_message=f"Copy of {source} at {repo['revision'][:12]}",
        ignore_patterns=SKIP,
        tracker_path=TRACKERS / f"{kind}-{name}", disable_tqdm=True), attempts=6)

    def check():
        remote = {f.path: f for f in api.list_repo_files(repo_id, kind) if f.type != "tree"}
        wrong = [f["path"] for f in files
                 if f["path"] not in remote or remote[f["path"]].size != f["size"]
                 or (remote[f["path"]].sha256 and remote[f["path"]].sha256 != f["sha256"])]
        if wrong:
            (TRACKERS / f"{kind}-{name}").unlink(missing_ok=True)  # commit them again next time
            raise RuntimeError(f"ModelScope files wrong or missing: {wrong[:5]}")

    retry(f"ModelScope check {name}", check, attempts=3)
    record(f"{kind}/{name}", modelscope=repo["revision"], ms_id=repo_id)
    log(f"ModelScope done: {repo_id}")


# ---------------------------------------------------------------- run

def todo(repo, target):
    return state.get(f"{repo['kind']}/{repo['name']}", {}).get(target) != repo["revision"]


def mirror_one(repo, client, targets):
    key = f"{repo['kind']}/{repo['name']}"
    need_gh = "github" in targets and todo(repo, "github")
    need_ms = "modelscope" in targets and client and todo(repo, "modelscope")
    if not need_gh and not need_ms:
        return False
    log(f"=== {key} ({repo['size'] / 1e9:.2f} GB) ->{' GitHub' if need_gh else ''}{' ModelScope' if need_ms else ''}")
    folder, files = download(repo)
    jobs = {}
    with ThreadPoolExecutor(2) as pool:
        if need_gh:
            jobs["github"] = pool.submit(to_github, repo, folder, files)
        if need_ms:
            jobs["modelscope"] = pool.submit(to_modelscope, repo, folder, files, client)
    failed = False
    for target, job in jobs.items():
        error = job.exception()
        if isinstance(error, Fatal):
            raise error
        record(key, **{f"{target}_error": f"{type(error).__name__}: {str(error)[:500]}" if error else None})
        if error:
            failed = True
            log(f"FAILED {target} {key}: {type(error).__name__}: {str(error)[:300]}")
    if not failed:
        shutil.rmtree(folder, ignore_errors=True)
    else:
        shutil.rmtree(folder, ignore_errors=True)  # the disk image is small; a retry downloads again
    shutil.rmtree(ROOT / "xet", ignore_errors=True)
    return True


def run(only, targets):
    repos = load(INVENTORY, None) or sys.exit("run `mirror.py inventory` first")
    if only:
        repos = [r for r in repos if r["name"] in only]
    if not ROOT.is_dir():
        sys.exit(f"{ROOT} is not mounted")
    failures, indexed = {}, False
    while True:
        client = modelscope() if "modelscope" in targets else None
        worked = False
        for repo in repos:
            key = f"{repo['kind']}/{repo['name']}"
            if failures.get(key, 0) >= 3:
                continue
            if "modelscope" in targets and not client:
                client = modelscope() if todo(repo, "modelscope") else None
            try:
                if mirror_one(repo, client, targets):
                    worked = True
                    entry = state.get(key, {})
                    if entry.get("github_error") or entry.get("modelscope_error"):
                        failures[key] = failures.get(key, 0) + 1
            except Fatal:
                raise
            except Exception as exc:
                failures[key] = failures.get(key, 0) + 1
                worked = True
                log(f"FAILED {key}: {type(exc).__name__}: {str(exc)[:300]}")
                time.sleep(60)
        left = [r for r in repos if any(todo(r, t) for t in targets) and failures.get(f"{r['kind']}/{r['name']}", 0) < 3]
        if not left:
            break
        if not only and not indexed and not any(todo(r, "github") for r in repos):
            finalize()  # GitHub is complete; the READMEs need not wait for ModelScope
            indexed = True
        if not worked:
            if client is None and "modelscope" in targets:
                log(f"waiting for the ModelScope login, {len(left)} repos left; checking again in 5 minutes")
                time.sleep(300)
            else:
                break
    status()


def status():
    repos = load(INVENTORY, [])
    for target in ("github", "modelscope"):
        done = [r for r in repos if not todo(r, target)]
        log(f"{target}: {len(done)}/{len(repos)} repos, "
            f"{sum(r['size'] for r in done) / 1e9:.1f}/{sum(r['size'] for r in repos) / 1e9:.1f} GB")
    for key, entry in state.items():
        for target in ("github", "modelscope"):
            if entry.get(f"{target}_error"):
                log(f"  problem {target} {key}: {entry[f'{target}_error'][:200]}")


# ---------------------------------------------------------------- READMEs

def human(size):
    return f"{size / 1e9:.2f} GB" if size >= 1e9 else f"{size / 1e6:.1f} MB"


def finalize():
    repos = load(INVENTORY, [])
    for kind in ("dataset", "model"):
        gh_repo = GH_REPO[kind]
        path = clone(kind)
        chosen = sorted((r for r in repos if r["kind"] == kind), key=lambda r: r["name"].lower())
        prefix = "datasets/" if kind == "dataset" else ""
        rows = []
        for r in chosen:
            entry = state.get(f"{kind}/{r['name']}", {})
            links = [f"[Hugging Face](https://huggingface.co/{prefix}{r['id']})"]
            if entry.get("modelscope"):
                links.append(f"[ModelScope](https://modelscope.ai/{kind}s/{entry['ms_id']})")
            if entry.get("assets"):
                links.append(f"[large files](https://github.com/{GH_OWNER}/{gh_repo}/releases/tag/{r['name']})")
            name = f"[{r['name']}]({r['name']}/)" if entry.get("github") else r["name"]
            rows.append(f"| {name} | {human(r['size'])} | {r['license_name'] or r['license'] or 'not stated'} | {' · '.join(links)} |")
        copied = sum(1 for r in chosen if not todo(r, "github"))
        example = min(chosen, key=lambda r: r["size"])["name"]
        other = "dataset" if kind == "model" else "model"
        text = f"""# Hugging Face {kind}s

Every public {kind} from [huggingface.co/{HF_USER}](https://huggingface.co/{HF_USER}) in one repository:
{copied} of {len(chosen)} {kind}s, {human(sum(r['size'] for r in chosen))} in total.
The {other}s are in [{GH_REPO[other]}](https://github.com/{GH_OWNER}/{GH_REPO[other]}).

Each folder holds the card and the small files. Large files are attached to a release named after the
{kind}. `files.json` in each folder lists every file with its size, sha256 and location.

## Download

Python 3.8 or newer, no packages needed.

```bash
git clone --depth 1 https://github.com/{GH_OWNER}/{gh_repo}.git
cd {gh_repo}
python3 download.py {example}
```

The files land in `downloads/{example}/`. Parts are joined and every file is checked against its sha256.

## {kind.capitalize()}s

| Name | Size | Licence | Links |
| --- | --- | --- | --- |
{chr(10).join(rows)}

## Licences

Each {kind} keeps its own licence. Read the card and the licence file in its folder before using it.

## Updating

Python cache files are left out. `tools/mirror.py` made this copy. It records what is done, so running it again only copies what changed.
"""
        (path / "README.md").write_text(text)
        shutil.copy(HERE / "download.py", path / "download.py")
        (path / "tools").mkdir(exist_ok=True)
        shutil.copy(HERE / "mirror.py", path / "tools" / "mirror.py")
        commit_and_push(path, ["README.md", "download.py", "tools"], "Update the index")
        retry("topics", lambda: github("PUT", f"/repos/{GH_OWNER}/{gh_repo}/topics",
                                       json={"names": ["huggingface", f"{kind}s", "machine-learning", "mirror"]}))
        retry("homepage", lambda: github("PATCH", f"/repos/{GH_OWNER}/{gh_repo}",
                                         json={"homepage": f"https://huggingface.co/{HF_USER}"}))
        log(f"README pushed to {gh_repo}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["inventory", "run", "status", "finalize"])
    parser.add_argument("--only", nargs="*", help="repo names")
    parser.add_argument("--targets", nargs="*", default=["github", "modelscope"], choices=["github", "modelscope"])
    args = parser.parse_args()
    try:
        if args.command == "inventory":
            inventory()
        elif args.command == "run":
            run(args.only, args.targets)
            if not args.only:
                finalize()
        elif args.command == "status":
            status()
        else:
            finalize()
    except Fatal as exc:
        log("STOPPED:", exc)
        sys.exit(2)
