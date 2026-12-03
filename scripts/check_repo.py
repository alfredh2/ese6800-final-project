"""Repository hygiene check (no GPU, no results/ needed). Usage: python scripts/check_repo.py  (or: make check)
1. every scripts/, configs/, src/, docs/, tests/ path mentioned in README.md, REPRODUCIBILITY.md and the Makefile exists
   (paths under results/ are outputs and are not checked; `*`, `{`, `<` and `...` patterns are skipped);
2. every tracked .py file compiles;
3. no tracked file contains a machine-specific absolute path (/home/..., /Users/...) outside binary figures;
4. no tracked file larger than 5 MB.
Exits non-zero on any failure."""
import ast, os, re, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
tracked = subprocess.run(["git", "ls-files"], capture_output=True, text=True, check=True).stdout.split()
bad = []

pat = re.compile(r"(?<![\w/.-])((?:scripts|configs|src|docs|tests)/[\w./{},*<>-]*[\w/}*>])")
for doc in ("README.md", "REPRODUCIBILITY.md", "Makefile"):
    if not os.path.exists(doc):
        bad.append(f"{doc} is missing"); continue
    for m in sorted(set(pat.findall(open(doc).read()))):
        if any(c in m for c in "*{<>") or "..." in m:
            continue
        if not os.path.exists(m) and not os.path.exists(m.rstrip("/")):
            bad.append(f"{doc}: referenced path does not exist: {m}")

for f in tracked:
    if f.endswith(".py"):
        try:
            ast.parse(open(f).read(), f)
        except SyntaxError as e:
            bad.append(f"does not parse: {f}: {e}")
    if os.path.getsize(f) > 5_000_000:
        bad.append(f"large tracked file ({os.path.getsize(f) / 1e6:.1f} MB): {f}")
    if f.endswith((".png", ".pdf", ".svg", ".pt", ".npz", ".npy", ".ckpt", ".csv")) and not f.endswith(".csv"):
        continue
    try:
        txt = open(f, errors="ignore").read()
    except OSError:
        continue
    if re.search(r"/home/[a-z]|/Users/[A-Za-z]", txt) and f != "scripts/check_repo.py":
        bad.append(f"machine-specific absolute path in {f}")

print(f"checked {len(tracked)} tracked files")
for b in bad:
    print("FAIL:", b)
sys.exit(1 if bad else 0)
