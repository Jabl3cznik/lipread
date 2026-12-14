"""Download the lip-reading model files (~1.2 GB) and check they are not damaged."""
import hashlib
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


def download(url, dest):
    tmp = dest + ".part"
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            progress(done, total)
    print()
    os.replace(tmp, dest)


def main():
    os.chdir(HERE)
    for repo, name, folder, want in FILES:
        os.makedirs(folder, exist_ok=True)
        dest = os.path.join(folder, name)
        if os.path.exists(dest) and (want is None or sha256(dest) == want):
            print(f"OK (already there): {dest}")
            continue
        print(f"Downloading {dest} ...")
        base = repo if repo.startswith("https://") else f"{BASE}/{repo}/resolve/main"
        download(f"{base}/{name}", dest)
        if want and sha256(dest) != want:
            os.remove(dest)
            sys.exit(f"{dest} was damaged while downloading. Run this script again.")
        print(f"OK: {dest}")
    print("All model files are ready.")


if __name__ == "__main__":
    main()
