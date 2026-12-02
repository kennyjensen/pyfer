"""Read assignment-based SIFDEF project files without executing a shell script."""

import os
import re
import shlex
import tempfile
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path

_selected = ContextVar("pyfer_sifdef", default=None)
identifier = re.compile(r"[A-Za-z0-9_-]+")
variable = re.compile(r"\$(?:\{([A-Za-z_][A-Za-z_0-9]*)\}|([A-Za-z_][A-Za-z_0-9]*))")


@dataclass(frozen=True)
class Project:
    aircraft: str
    analysis: str
    database: Path
    histories: Path
    batch: Path
    plots: Path


def read_sifdef(path):
    path = Path(path).resolve()
    env = dict(os.environ)
    fields = {}
    for lineno, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
            if re.fullmatch(
                r"[A-Za-z_][A-Za-z_0-9]*(?:\s+[A-Za-z_][A-Za-z_0-9]*)*", line
            ):
                continue
        key, sep, raw = line.partition("=")
        if (
            not sep
            or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", key)
            or any(c in raw for c in ("`", "$("))
        ):
            raise ValueError(f"unsupported SIFDEF statement at line {lineno}")
        parts = shlex.split(raw, comments=True)
        if len(parts) > 1:
            raise ValueError(f"expected one assignment value at SIFDEF line {lineno}")
        value = parts[0] if parts else ""
        if not raw.lstrip().startswith("'"):

            def expand(match, line_number=lineno):
                name = match[1] or match[2]
                if name not in env:
                    raise ValueError(
                        f"undefined SIFDEF variable {name} at line {line_number}"
                    )
                return env[name]

            value = variable.sub(expand, value)
        fields[key] = env[key] = value
    aircraft, analysis = fields.get("ARCRFT", ""), fields.get("ANALYSIS", "")
    if not identifier.fullmatch(aircraft) or not identifier.fullmatch(analysis):
        raise ValueError("SIFDEF requires valid ARCRFT and ANALYSIS identifiers")
    for key in ("THLOC", "LOGDEF"):
        if not fields.get(key):
            raise ValueError(f"SIFDEF requires {key}")

    def location(key, default):
        return (path.parent / fields.get(key, default)).resolve()

    logdir = location("LOGDEF", ".")
    store = logdir / ".pyfer" / aircraft
    previous_store = logdir / ".open-cifer" / aircraft
    if not store.exists() and previous_store.is_dir():
        store = previous_store

    return Project(
        aircraft,
        analysis,
        store,
        location("THLOC", "."),
        location("BATDIR", "jobs"),
        location("PLTDIR", "plots"),
    )


@contextmanager
def use_sifdef(path):
    """Apply a named project in this execution context."""
    token = _selected.set(read_sifdef(path))
    try:
        yield _selected.get()
    finally:
        _selected.reset(token)


def current_project():
    if _selected.get() is not None:
        return _selected.get()
    path = Path(os.environ.get("DEFLOC", ".")) / "SIFDEF"
    if path.is_file():
        return read_sifdef(path)
    return None


def database(directory=None):
    if directory is not None:
        return Path(directory)
    project = current_project()
    if project:
        return project.database
    return Path(os.environ.get("PYFER_DATABASE", os.environ.get("CIFER_DATABASE", ".")))


def results(default=None):
    project = current_project()
    if project:
        return project.database / "results"
    fallback = default if default is not None else database() / "results"
    return Path(
        os.environ.get("PYFER_RESULTS", os.environ.get("CIFER_RESULTS", fallback))
    )


def histories(default="."):
    project = current_project()
    return project.histories if project else Path(os.environ.get("THLOC", default))


def create_project(aircraft, analysis, dbdir, thdir):
    if not all(identifier.fullmatch(s) for s in (aircraft, analysis)):
        raise ValueError("invalid aircraft or analysis identifier")
    directory = Path(os.environ.get("DEFLOC", "."))
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"SIFDEF.{aircraft}.{analysis}"
    values = {
        "ARCRFT": aircraft,
        "ANALYSIS": analysis,
        "LOGDEF": str(Path(dbdir).resolve()),
        "THLOC": str(Path(thdir).resolve()),
    }
    with path.open("x") as stream:
        for key, value in values.items():
            print(f"export {key}={shlex.quote(value)}", file=stream)
    return path


def select_project(parent):
    path = Path(parent).resolve()
    project = read_sifdef(path)
    directory = Path(os.environ.get("DEFLOC", ".")).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as stream:
        temp = Path(stream.name)
        stream.write(path.read_bytes())
        if directory != path.parent:
            # Preserve relative path meanings when copying an external parent.
            for key, folder in (
                ("THLOC", project.histories),
                ("LOGDEF", project.database.parent.parent),
                ("BATDIR", project.batch),
                ("PLTDIR", project.plots),
            ):
                stream.write(f"\nexport {key}={shlex.quote(str(folder))}\n".encode())

    try:
        temp.replace(directory / "SIFDEF")
    finally:
        temp.unlink(missing_ok=True)
    return directory / "SIFDEF"
