"""Results utilities for saved DERIVID and VERIFY jobs."""

from pathlib import Path

import numpy as np


def report(stage, result):
    if stage == "PRINTRESULT":
        kind = "VERREPORT" if "rmse" in result else "DERREPORT"
        text = report(kind, result)
        return text + "\n\n" + report("MATRICES", result) if "model" in result else text
    if stage == "PARAMDUMP":
        import csv
        import io

        out = io.StringIO()
        writer = csv.writer(out, lineterminator="\n")
        fields = ["cr_bound", "cr_percent", "insensitivity_percent"]
        writer.writerow(["parameter", "estimate", "fixed", *fields])
        for name, value in result["parameters"].items():
            accuracy = result.get("parameter_accuracy", {}).get(name, {})
            writer.writerow(
                [
                    name,
                    value,
                    name in result.get("fixed_parameters", {}),
                    *(accuracy.get(k) for k in fields),
                ]
            )
        return out.getvalue().rstrip("\n")
    if stage == "MATRICES":
        model = result.get("model", result)
        if "F" not in model:
            raise ValueError("a state-space result or model is required")
        parts = []
        matrices = {k: v for k, v in model.items() if k != "sensors"}
        for sensor in model.get("sensors", []):
            path = f"{sensor['output']}/{sensor.get('control', 'all')}"
            for field in ("numerator", "denominator"):
                matrices[f"Sensor {path} {field}"] = sensor[field]
        for key, value in matrices.items():
            matrix = np.atleast_2d(np.asarray(value, dtype=float))
            parts.append(r"\begin{tabular}{" + "r" * matrix.shape[1] + "}")
            parts.append(
                r"\multicolumn{" + str(matrix.shape[1]) + "}{c}{" + key + r"} \\"
            )
            parts.extend(" & ".join(f"{v:.8g}" for v in row) + r" \\" for row in matrix)
            parts.append(r"\end{tabular}")
        return "\n".join(parts)
    if stage == "VERREPORT":
        rows = ["Observer  RMSE"]
        rows.extend(
            f"{name:<9} {r:.7g}"
            for name, r in zip(result["outputs"], result["rmse"], strict=True)
        )
        for metric in ["jrms", "tic"]:
            if metric in result:
                rows.append(f"{metric.upper():<9} {result[metric]}")
        return "\n".join(rows)
    rows = ["Parameter        Estimate        CR %       Insensitivity %"]
    for name, value in result["parameters"].items():
        acc = result.get("parameter_accuracy", {}).get(name, {})
        cr, ins = (acc.get(k) for k in ["cr_percent", "insensitivity_percent"])
        rows.append(f"{name:<13} {value:11.5g}    {number(cr):>9}    {number(ins):>9}")
    for item in result.get("response_costs", []):
        rows.append(
            f"Observer {item['output']} / control {item['control']}    J = {item['cost']:.6g}"
        )
    rows.append(f"Cost    {result['cost']:.6g}")
    return "\n".join(rows)


def number(value):
    return "—" if value is None else f"{value:.5g}"


def comparison_table(stage, runs):
    """Align parameters, paths and observers by name across saved results."""
    rows = {}

    def put(key, index, value):
        rows.setdefault(key, [""] * len(runs))[index] = number(value)

    for i, (_, result) in enumerate(runs):
        if stage == "DERREPORT":
            for name, value in result["parameters"].items():
                put(name, i, value)
                accuracy = result.get("parameter_accuracy", {}).get(name, {})
                for field, label in [
                    ("cr_percent", "CR %"),
                    ("insensitivity_percent", "insensitivity %"),
                ]:
                    put(f"{name} {label}", i, accuracy.get(field))
            for obs in result.get("response_costs", []):
                put(f"J {obs['output']}/{obs['control']}", i, obs["cost"])
            put("Mean cost", i, result["cost"])
        else:
            for name, value in zip(result["outputs"], result["rmse"], strict=True):
                put(f"{name} RMSE", i, value)
            for metric in ["jrms", "tic"]:
                put(metric.upper(), i, result.get(metric))
    header = ["Metric", *[label for label, _ in runs]]
    return "\n".join(
        "\t".join(row)
        for row in [header, *[[name, *values] for name, values in rows.items()]]
    )


def plot_results(stage, runs, target):
    from matplotlib.figure import Figure

    series = {}
    for label, result in runs:
        if stage == "VERPLOT":
            if "measured" not in result:
                raise ValueError("rerun VERIFY to save the measured trace")
            t = np.arange(result["samples"]) * result["dt"] + result.get(
                "time_origin", 0
            )
            for j, name in enumerate(result["outputs"]):
                series.setdefault(name, []).append(
                    (
                        label,
                        t,
                        np.array(result["measured"])[:, j],
                        np.array(result["prediction"])[:, j],
                    )
                )
        else:
            if "curves" not in result:
                raise ValueError(
                    "rerun DERIVID to save the measured and fitted responses"
                )
            for curve in result["curves"]:
                key = (curve["output"], curve["control"])
                for field in ["db", "phase"]:
                    series.setdefault((key, field), []).append(
                        (
                            label,
                            curve["omega"],
                            curve["measured_" + field],
                            curve["fitted_" + field],
                        )
                    )
    if not series:
        raise ValueError("no saved curves to plot")
    cols = 1 if stage == "VERPLOT" else 2
    rows = (len(series) + cols - 1) // cols
    fig = Figure(figsize=(8.5, 2.6 * rows + 0.8), layout="constrained")
    axes = fig.subplots(rows, cols, squeeze=False)
    for ax, (key, traces) in zip(axes.flat, series.items(), strict=True):
        for i, (label, x, y, pred) in enumerate(traces):
            draw = ax.plot if stage == "VERPLOT" else ax.semilogx
            display = (label + " ") if len(runs) > 1 else ""
            draw(x, y, color=f"C{i}", alpha=0.7, label=display + "measured")
            draw(x, pred, "--", color=f"C{i}", label=display + "model")
        if stage == "VERPLOT":
            ax.set_ylabel(key)
        else:
            (output, control), field = key
            ax.set_title(f"Observer {output} / control {control}")
            ax.set_ylabel("Magnitude (dB)" if field == "db" else "Phase (deg)")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("Time (s)" if stage == "VERPLOT" else "Frequency (rad/s)")
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=150)
