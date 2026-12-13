"""Fetch the two public source repositories at pinned commits (reproducible raw data).

python scripts/fetch_raw.py --out data/raw --casie-commit <sha> --textee-commit <sha>
Creates data/raw/CASIE and data/raw/TextEE. Article text is NOT committed to git; DVC tracks it.
"""
import argparse, os, shutil, subprocess

REPOS = {"CASIE": "https://github.com/Ebiquity/CASIE", "TextEE": "https://github.com/ej0cl6/TextEE"}


def run(*cmd):
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--casie-commit", required=True)
    ap.add_argument("--textee-commit", required=True)
    a = ap.parse_args()
    for name, sha in (("CASIE", a.casie_commit), ("TextEE", a.textee_commit)):
        dst = os.path.join(a.out, name)
        shutil.rmtree(dst, ignore_errors=True)
        os.makedirs(a.out, exist_ok=True)
        run("git", "clone", "-q", REPOS[name], dst)
        run("git", "-C", dst, "checkout", "-q", sha)
        shutil.rmtree(os.path.join(dst, ".git"), ignore_errors=True)  # keep content, drop history (stable hashes)
        print(f"{name} @ {sha[:8]} -> {dst}")


if __name__ == "__main__":
    main()
