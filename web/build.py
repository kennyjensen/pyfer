"""Build the relocatable Pyfer browser app. Run from any working directory."""

import argparse
import hashlib
import json
import re
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

WEB = Path(__file__).resolve().parent
ROOT = WEB.parent
sys.path.insert(0, str(ROOT))
from bridge import analyze, export_results

VERSION = "0.28.3"
CDN = f"https://cdn.jsdelivr.net/pyodide/v{VERSION}/full/"
HASHES = {
    "pyodide-lock.json": "f6e6f42f451f42affbbcddb00e8c9a3278dcbf399f57aab9f3f568839a7ff4a6",
    "pyodide.asm.js": "b22e5831eade9ff10e6fe2c811c68688cd91f10154377b4f80debcf5bafa1e56",
    "pyodide.asm.wasm": "5effb6a1a6cc4a1a85bec4622701aa797c031e1de923cbbaf2ad47abdc4ab325",
    "pyodide.mjs": "635a6da3218fe4e5668da595acfe8b5ce77453d597d602f19a423dd250653441",
    "python_stdlib.zip": "71fee17f88a6260ec8c9c7c063533ee59c021fdc88a1ce76247378d3c4a35f4c",
}
LICENSES = {
    "PYODIDE-LICENSE": (
        f"https://raw.githubusercontent.com/pyodide/pyodide/{VERSION}/LICENSE",
        "1f256ecad192880510e84ad60474eab7589218784b9a50bc7ceee34c2b91f1d5",
    ),
    "CPYTHON-LICENSE": (
        "https://raw.githubusercontent.com/python/cpython/v3.13.2/LICENSE",
        "78b12c3a81360b357002334f0e70ea0e92eebf7a9b358805c03c48484945f3bb",
    ),
    "OPENBLAS-LICENSE": (
        "https://raw.githubusercontent.com/OpenMathLib/OpenBLAS/v0.3.26/LICENSE",
        "190b5a9c8d9723fe958ad33916bd7346d96fab3c5ea90832bb02d854f620fcff",
    ),
}
NASA = {
    "case": "NASASHRT",
    "inputs": ["ETA"],
    "outputs": ["Q"],
    "records": [{"path": "short.ct"}],
    "windows": [4],
    "band": [1, 10],
    "overlap": 0.5,
    "points": 361,
}
EXAMPLES = [
    (
        "nasa",
        "NASA short sweep",
        "Longitudinal pitch response",
        "nasa_sweeps",
        NASA,
        ["short.ct", "short_reference.csv"],
        "FRESPID",
    ),
    (
        "yaw",
        "XV-15 hover yaw",
        "Rudder to yaw rate",
        "xv15",
        "hover.json",
        ["yaw_frequency.csv", "rudder_step.ct"],
        "NAVFIT",
    ),
    (
        "roll",
        "XV-15 roll sweep",
        "Aileron to roll rate",
        "xv15",
        "roll.json",
        ["roll_sweep.ct"],
        "COMPOSITE",
    ),
    (
        "heave",
        "Lawler heave",
        "Collective to vertical acceleration",
        "lawler",
        "heave.json",
        ["flight.csv"],
        "DERIVID",
    ),
]


def fetch(cache, name, checksum, url=None):
    path = cache / name

    def valid(p):
        return p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest() == checksum

    if not valid(path):
        print(f"Fetching {name}", flush=True)
        with tempfile.NamedTemporaryFile(dir=cache, delete=False) as stream:
            tmp = Path(stream.name)
        try:
            with (
                urllib.request.urlopen(url or CDN + name, timeout=120) as response,
                tmp.open("wb") as out,
            ):
                shutil.copyfileobj(response, out)
            if not valid(tmp):
                raise ValueError(f"Checksum mismatch for {name}")
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    return path


def build(dist, cache):
    cache.mkdir(parents=True, exist_ok=True)
    dist.mkdir(parents=True, exist_ok=True)
    shutil.copytree(WEB / "src", dist, dirs_exist_ok=True)
    (dist / ".nojekyll").touch()
    version = re.search(
        r'^version = "([^"]+)"', (ROOT / "pyproject.toml").read_text(), re.MULTILINE
    ).group(1)
    (dist / "version.txt").write_text(version)
    runtime = dist / "runtime"
    runtime.mkdir(exist_ok=True)
    for name, digest in HASHES.items():
        shutil.copy2(fetch(cache, name, digest), runtime / name)
    packages = json.loads((runtime / "pyodide-lock.json").read_text())["packages"]
    for name in ["libopenblas", "numpy", "scipy"]:
        p = packages[name]
        shutil.copy2(
            fetch(cache, p["file_name"], p["sha256"]), runtime / p["file_name"]
        )
    for name, (url, digest) in LICENSES.items():
        shutil.copy2(fetch(cache, name, digest, url), runtime / (name + ".txt"))
    with ZipFile(dist / "engine.zip", "w", ZIP_DEFLATED) as archive:
        for p in sorted((ROOT / "pyfer").glob("*.py")):
            archive.write(p, "pyfer/" + p.name)
        archive.write(WEB / "bridge.py", "browser_bridge.py")
        archive.write(ROOT / "LICENSE", "LICENSE")
    shutil.copy2(ROOT / "LICENSE", dist / "LICENSE.txt")
    catalog = []
    for key, title, subtitle, folder, cfg, names, stage in EXAMPLES:
        data = ROOT / "examples" / folder
        case = json.loads((data / cfg).read_text()) if isinstance(cfg, str) else cfg
        target = dist / "cases" / key
        target.mkdir(parents=True, exist_ok=True)
        reference = "short_reference.csv" if key == "nasa" else None
        with tempfile.TemporaryDirectory() as d:
            job = Path(d)
            for name in names:
                shutil.copy2(data / name, job / name)
                shutil.copy2(data / name, target / name)
            preview = analyze(job, case, stage, reference)
            (target / "view.json").write_text(preview)
            export_results(job, target / "result.zip")
        catalog.append(
            {
                "id": key,
                "title": title,
                "subtitle": subtitle,
                "case": case,
                "files": names,
                "stage": stage,
                "reference": reference,
            }
        )
    (dist / "catalog.json").write_text(json.dumps(catalog, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=WEB / ".cache" / VERSION)
    build(WEB / "dist", parser.parse_args().cache)
