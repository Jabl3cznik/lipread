"""Download the lip-reading model files (~1.2 GB) and check they are not damaged."""
import hashlib
import json
import tempfile
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = "https://huggingface.co/Amanvir"
FILES = [
    # (repo, file, destination folder, sha256 or None)
    ("LRS3_V_WER19.1", "model.json", "benchmarks/LRS3/models/LRS3_V_WER19.1", None),
    ("LRS3_V_WER19.1", "model.pth", "benchmarks/LRS3/models/LRS3_V_WER19.1",
     "e740cef369abeabd0ba2c18e37a0661342e1d94d432d6caa77755a11821d8fe3"),
    ("lm_en_subword", "model.json", "benchmarks/LRS3/language_models/lm_en_subword", None),
    ("lm_en_subword", "model.pth", "benchmarks/LRS3/language_models/lm_en_subword",
     "c75aa39020dec98f432c8689b145d3f4cc407d4daa90a0c64202386c34f83c18"),
    # tokenizer, only needed for tools/personalize.py (Apache 2.0, from mpc001/auto_avsr)
    ("https://raw.githubusercontent.com/mpc001/auto_avsr/182b62837773ab01052d4ac21ef1d2203ea7d267/spm/unigram",
     "unigram5000.model", "benchmarks/spm",
     "2c1d648ccf5fdce6612ecbea2ffbd1cab5aabc90458781186175c3911c4bdb1e"),
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def progress(done, total):
    if total > 0:
        pct = done * 100 // total
        sys.stdout.write(f"\r  {done >> 20} / {total >> 20} MB ({pct}%)")
        sys.stdout.flush()


def config_digest(repo, name):
    """Get the upstream Git blob ID for a small, non-LFS configuration file."""
    url = f"https://huggingface.co/api/models/Amanvir/{repo}/tree/main"
    with urllib.request.urlopen(url, timeout=30) as response:
        for entry in json.load(response):
            if entry["path"] == name and "lfs" not in entry:
                return entry["oid"]
    raise ValueError(f"No upstream digest for {repo}/{name}")


def verified(path, want):
    if len(want) == 64:
        return sha256(path) == want
    if len(want) != 40 or os.path.getsize(path) > 4 * 1024 * 1024:
        return False
    with open(path, "rb") as f:
        data = f.read()
    header = f"blob {len(data)}\0".encode()
    if hashlib.sha1(header + data).hexdigest() != want:
        return False
    try:
        config = json.loads(data)
    except (ValueError, UnicodeError):
        return False
    return isinstance(config, dict) or (
        isinstance(config, list) and len(config) == 3 and isinstance(config[2], dict)
    )


def download(url, dest, want):
    with tempfile.NamedTemporaryFile(dir=os.path.dirname(dest), suffix=".part", delete=False) as f:
        tmp = f.name
    try:
        with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
            total = int(r.headers.get("Content-Length", 0))
            done = 0
            while chunk := r.read(1 << 20):
                f.write(chunk)
                done += len(chunk)
                progress(done, total)
        if not verified(tmp, want):
            raise ValueError(f"Verification failed for {dest}. Check the source and retry.")
        os.replace(tmp, dest)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def main():
    for repo, name, folder, want in FILES:
        folder = os.path.join(HERE, folder)
        os.makedirs(folder, exist_ok=True)
        dest = os.path.join(folder, name)
        want = want or config_digest(repo, name)
        if os.path.exists(dest) and verified(dest, want):
            print(f"OK (already there): {dest}")
            continue
        print(f"Downloading {dest} ...")
        base = repo if repo.startswith("https://") else f"{BASE}/{repo}/resolve/main"
        download(f"{base}/{name}", dest, want)
        print(f"OK: {dest}")
    print("All model files are ready.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as error:
        sys.exit(f"Model installation failed: {error}")
