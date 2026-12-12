"""Pack every run's result JSON, manifest and log into results/run_outputs.tar.gz (no model weights).
Machine-specific paths and host names are replaced, so the archive can be published.
Usage (from the repo root, on a compute node): python scripts/pack_run_outputs.py"""
import io, os, re, sys, tarfile, json
from pathlib import Path
assets = Path(os.environ["MARS_ASSETS"]).resolve()
out = assets / "output"
home = str(Path.home())
user = Path.home().name
subs = [(str(assets), "$MARS_ASSETS"), (os.path.realpath(str(assets)), "$MARS_ASSETS"), (home, "$HOME"), (user, "user")]
# extra site-specific strings to replace (e.g. host or partition names): SCRUB="name1,name2"
subs += [(w, "redacted") for w in os.environ.get("SCRUB", "").split(",") if w]
def clean(t):
    for a, b in subs:
        t = a.sub(b, t) if hasattr(a, "sub") else t.replace(a, b)
    return t
files = [(p, "output/" + str(p.relative_to(out))) for p in sorted(out.rglob("*.json"))]
logdir = Path("logs/runs")
files += [(p, "logs/runs/" + p.name) for p in sorted(logdir.glob("*.log"))]
dst = Path("results/run_outputs.tar.gz")
n = 0
with tarfile.open(dst, "w:gz") as tar:
    for p, name in files:
        txt = clean(p.read_text(errors="replace"))
        if name.endswith(".json"):
            json.loads(txt)  # still valid JSON
        data = txt.encode()
        ti = tarfile.TarInfo(name); ti.size = len(data); ti.mtime = int(p.stat().st_mtime)
        tar.addfile(ti, io.BytesIO(data)); n += 1
blob = b""
with tarfile.open(dst) as tar:
    for m in tar.getmembers():
        blob += tar.extractfile(m).read()
bad = [w for w in [user, home, str(assets)] + os.environ.get("SCRUB", "").split(",") if w and w.encode() in blob]
print(f"packed {n} files, {dst.stat().st_size/1e6:.1f} MB; leaks: {bad or 'none'}")
sys.exit(1 if bad else 0)
