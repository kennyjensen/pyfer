import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import linalg

from . import session
from .case import run
from .exchange import destination, getfr, response_columns, writefr
from .model import StateSpace
from .utilities import arithmetic, bandwidth, margins, plot_arrays, qplot, rms

PROGRAMS = ("FRESPID", "MISOSA", "COMPOSITE", "DERIVID", "VERIFY", "NAVFIT")
MENU = {str(i): name for i, name in enumerate(PROGRAMS, 1)}
MENU.update(
    {
        "7": "RMS",
        "8": "MARGINS",
        "9": "ARITHMETIC",
        "12": "CASES",
        "15": "IMPORT",
        "16": "SELECT",
        "17": "CREATE",
        "31": "DERPLOT",
        "32": "VERPLOT",
        "33": "DERREPORT",
        "34": "VERREPORT",
        "35": "PRINTRESULT",
        "36": "CASEPLOT",
        "37": "MATRICES",
        "18": "SEARCH",
        "19": "QPLOT",
        "20": "PRINT",
        "38": "EIGENVALUES",
        "39": "PARAMDUMP",
    }
)
USAGE = {
    "RMS": "RESPONSE [INPUT|OUTPUT [LOW HIGH]]",
    "MARGINS": "RESPONSE",
    "ARITHMETIC": "LEFT OPERATOR RIGHT RESULT",
    "CASES": "[PROGRAM_CODE]",
    "SELECT": "PARENT_SIFDEF",
    "CREATE": "AIRCRAFT ANALYSIS DATABASE_DIR HISTORY_DIR",
    "DERPLOT": "CASE_OR_RESULT_JSON [...] OUTPUT_FILE",
    "VERPLOT": "CASE_OR_RESULT_JSON [...] OUTPUT_FILE",
    "DERREPORT": "CASE_OR_RESULT_JSON [...]",
    "VERREPORT": "CASE_OR_RESULT_JSON [...]",
    "PRINTRESULT": "RESULT_JSON",
    "PARAMDUMP": "CASE_OR_RESULT_JSON [OUTPUT_FILE]",
    "CASEPLOT": "OUTPUT_FILE RESPONSE ARRAY [RESPONSE ARRAY ...]",
    "MATRICES": "RESULT_JSON",
    "IMPORT": "NAME ASCII_FILE",
    "SEARCH": "[GLOB]",
    "QPLOT": "OUTPUT_FILE RESPONSE [RESPONSE ...]",
    "PRINT": "RESPONSE",
    "EIGENVALUES": "MODEL_JSON [VECTORS]",
}


def execute(stage, args):
    if stage == "SELECT" and len(args) == 1:
        print(session.select_project(args[0]))
        return
    if stage == "CREATE" and len(args) == 4:
        parent = session.create_project(*args)
        session.select_project(parent)
        print(parent)
        return
    root = session.database()
    out = session.results(root / "results")

    def result_file(arg, program):
        path = Path(arg)
        if not path.is_file() and path.name == arg and not path.suffix:
            path = out / f"{arg}_{program}.json"
        return json.loads(path.read_text())

    if stage in PROGRAMS:
        if len(args) != 1:
            raise ValueError(f"{stage} requires one case name or file")
        path = Path(args[0])
        if not path.is_file():
            native = root / (args[0] + ".json")
            if native.is_file():
                path = native
            elif stage in PROGRAMS[:3]:
                from . import legacy

                getattr(legacy, stage.lower())(args[0], 3, directory=root)
                return
        for output in run(stage, path):
            print(output)
        return
    if stage in {"DERPLOT", "VERPLOT"} and 2 <= len(args) <= 6:
        from .reports import plot_results

        target = Path(args[-1])
        project = session.current_project()
        if project:
            target = project.plots / target
        program = "DERIVID" if stage == "DERPLOT" else "VERIFY"
        plot_results(
            stage,
            [(Path(arg).stem, result_file(arg, program)) for arg in args[:-1]],
            target,
        )
        print(target)
    elif stage == "CASEPLOT" and 3 <= len(args) <= 11 and len(args) % 2:
        plot_arrays(args[1::2], args[2::2], args[0], directory=out)
        print(args[0])
    elif stage in {"DERREPORT", "VERREPORT"} and 2 <= len(args) <= 5:
        from .reports import comparison_table

        program = "DERIVID" if stage == "DERREPORT" else "VERIFY"
        print(
            comparison_table(
                stage, [(Path(arg).stem, result_file(arg, program)) for arg in args]
            )
        )
    elif stage == "PARAMDUMP" and len(args) == 2:
        from .reports import report

        with destination(Path(args[1])) as temp:
            temp.write_text(report(stage, result_file(args[0], "DERIVID")) + "\n")
        print(args[1])
    elif (
        stage in {"DERREPORT", "VERREPORT", "MATRICES", "PRINTRESULT", "PARAMDUMP"}
        and len(args) == 1
    ):
        from .reports import report

        result = result_file(args[0], "VERIFY" if stage == "VERREPORT" else "DERIVID")
        print(report(stage, result))
    elif stage == "CASES" and not args:
        for p in sorted([*root.glob("*.json"), *(root / "cases").glob("*.json")]):
            print(p.stem)
    elif stage == "CASES" and len(args) == 1:
        from .legacy import caselist

        for name in caselist(int(args[0])):
            print(name)
    elif stage == "SEARCH" and len(args) <= 1:
        import fnmatch

        for p in sorted(out.glob("*.txt")):
            if fnmatch.fnmatchcase(p.stem, args[0] if args else "*"):
                print(p.stem)
    elif stage == "RMS" and len(args) in (1, 2, 4):
        which = args[1].upper() if len(args) > 1 else "INPUT"
        if which not in {"INPUT", "OUTPUT"}:
            raise ValueError("select INPUT or OUTPUT")
        values = getfr(args[0], directory=out)
        band = list(map(float, args[2:])) if len(args) == 4 else None
        ms, root_ms = rms(values[0], values[4 if which == "INPUT" else 5], band)
        print(json.dumps({"mean_square": ms, "rms": root_ms}))
    elif stage == "MARGINS" and len(args) == 1:
        arr = getfr(args[0], directory=out)
        print(
            json.dumps(
                margins(arr[0], arr[7] + 1j * arr[8])
                | bandwidth(arr[0], arr[1], arr[2]),
                indent=2,
            )
        )
    elif stage == "ARITHMETIC" and len(args) == 4:
        print(arithmetic(*args, directory=out))
    elif stage == "QPLOT" and len(args) >= 2:
        qplot(args[1:], args[0], directory=out)
        print(args[0])
    elif stage == "PRINT" and len(args) == 1:
        print(args[0])
        np.savetxt(sys.stdout, np.column_stack(getfr(args[0], directory=out)))
    elif stage == "IMPORT" and len(args) == 2:
        with open(args[1]) as stream:
            stream.readline()
            arrays = response_columns(stream)
        print(writefr(args[0], *arrays, directory=out))
    elif stage == "EIGENVALUES" and (
        len(args) == 1 or len(args) == 2 and args[1].upper() == "VECTORS"
    ):
        model = json.loads(Path(args[0]).read_text())
        ss = StateSpace(**model.get("model", model))
        if len(args) == 1:
            print(*linalg.eigvals(ss.F, ss.M), sep="\n")
        else:
            eigenvalues, vectors = linalg.eig(ss.F, ss.M)
            for value, vector in zip(eigenvalues, vectors.T, strict=True):
                print(value, vector)
    else:
        raise ValueError(f"usage: {stage} {USAGE[stage]}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="pyfer",
        description="Frequency-domain system identification",
        epilog="Run with no arguments to open the numbered menu.",
    )
    parser.add_argument(
        "program", nargs="?", type=str.upper, choices=[*MENU, *MENU.values()]
    )
    parser.add_argument(
        "--sifdef", help="activate an assignment-based project file for this command"
    )
    parser.add_argument("arguments", nargs="*", metavar="ARG")
    args = parser.parse_args(argv)
    if args.sifdef:
        try:
            with session.use_sifdef(args.sifdef):
                return _dispatch(args)
        except (ValueError, OSError) as err:
            parser.error(str(err))
    return _dispatch(args)


def _dispatch(args):
    interactive = args.program is None
    while True:
        try:
            if interactive:
                import shlex

                for number, name in MENU.items():
                    print(f"{number:>2}  {name}")
                selected = input("Program (Return to exit) > ").strip().upper()
                if not selected:
                    return 0
                stage = MENU.get(selected, selected)
                if stage in PROGRAMS:
                    item = input("Case name or file > ").strip()
                    root = session.database()
                    path = Path(item)
                    if not path.is_file() and path.suffix != ".json":
                        path = root / (item + ".json")
                    legacy_record = root / "cases" / f"{stage}_{item}.json"
                    if (
                        not path.is_file()
                        and not legacy_record.is_file()
                        or path.is_file()
                        and input("Edit case before running? [N] > ").strip().upper()
                        == "Y"
                    ):
                        from .forms import edit

                        params = [str(edit(stage, path))]
                    else:
                        params = [item]
                elif stage in USAGE:
                    params = (
                        shlex.split(input(f"{USAGE[stage]} > ")) if USAGE[stage] else []
                    )
                else:
                    raise ValueError("unknown program")
            else:
                stage, params = MENU.get(args.program, args.program), args.arguments
            execute(stage, params)
        except EOFError:
            return 0
        except (
            OSError,
            ValueError,
            KeyError,
            IndexError,
            TypeError,
            RuntimeError,
            ImportError,
        ) as err:
            print(f"pyfer: {err}", file=sys.stderr)
            if not interactive:
                return 1
        if not interactive:
            return 0
