"""Frequency-domain model fitting and independent time-history verification."""

from dataclasses import dataclass

import numpy as np
from scipy import linalg, optimize, signal

from .constraints import ModelConstraints
from .sensors import Sensors, instrumented_system

DERIVID_PHASE_SCALE = 1 / np.sqrt(0.01745)


@dataclass
class Observation:
    omega: np.ndarray
    transfer: np.ndarray
    weight: np.ndarray
    output: int = 0
    control: int = 0

    def __post_init__(self):
        self.omega = np.asarray(self.omega, dtype=float)
        self.transfer = np.asarray(self.transfer, dtype=complex)
        self.weight = np.broadcast_to(self.weight, self.omega.shape)
        if (
            self.omega.ndim != 1
            or self.transfer.shape != self.omega.shape
            or not self.omega.size
            or np.any(self.omega <= 0)
            or np.any(np.diff(self.omega) <= 0)
            or np.any(self.weight < 0)
            or not np.any(self.weight > 0)
            or np.any(abs(self.transfer) == 0)
            or not all(
                np.all(np.isfinite(a)) for a in (self.omega, self.transfer, self.weight)
            )
        ):
            raise ValueError("invalid frequency, transfer or weights")


def _residual(predicted, observation, phase_scale):
    ratio = predicted / observation.transfer
    magnitude = 20 * np.log10(np.maximum(np.abs(ratio), 1e-100))
    phase = np.angle(ratio, deg=True) / phase_scale
    return np.r_[
        magnitude * np.sqrt(observation.weight), phase * np.sqrt(observation.weight)
    ]


def _jacobian(fun, x, bounds):
    """Finite differences for a vector-valued function, respecting box bounds."""
    lower, upper = np.broadcast_arrays(*bounds, x)[:2]
    base = np.atleast_1d(fun(x))
    jac = np.zeros((len(base), len(x)))
    for i, value in enumerate(x):
        step = np.cbrt(np.finfo(float).eps) * max(1, abs(value))
        plus, minus = x.copy(), x.copy()
        plus[i] = min(value + step, upper[i])
        minus[i] = max(value - step, lower[i])
        try:
            right = np.atleast_1d(fun(plus))
        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
            right, plus = base, x
        try:
            left = np.atleast_1d(fun(minus))
        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
            left, minus = base, x
        if plus[i] == minus[i]:
            raise ValueError("cannot differentiate model within its parameter domain")
        jac[:, i] = (right - left) / (plus[i] - minus[i])
    return jac


def _fit(residual, initial, bounds, constraints=()):
    if not len(initial):
        for entry in constraints:
            value = entry["fun"](np.empty(0))
            if (abs(value) if entry["type"] == "eq" else -value) > 1e-8:
                raise ValueError("fixed model violates a relation")
        errors = residual(np.empty(0))
        return optimize.OptimizeResult(
            x=np.empty(0),
            fun=errors,
            cost=float(0.5 * errors @ errors),
            jac=np.empty((len(errors), 0)),
            success=True,
        )
    if constraints:
        initial = np.asarray(initial, float)
        lo, hi = np.broadcast_arrays(*bounds, initial)[:2]
        scale = max(1.0, np.linalg.norm(residual(initial)) ** 2 / 2)

        def model_at_trial(x):
            try:
                return x, residual(x)
            except (ValueError, ArithmeticError, np.linalg.LinAlgError):
                # SLSQP may try infeasible points, e.g. a negative derived
                # delay. Extend from the valid side only for such trials.
                for rule in constraints:
                    v = rule["fun"](x)
                    if (rule["type"] == "eq" and v != 0) or v < 0:
                        break
                else:
                    raise
            inside, outside = initial, x
            r = residual(inside)
            for _ in range(48):
                mid = (inside + outside) / 2
                try:
                    r_mid = residual(mid)
                except (ValueError, ArithmeticError, np.linalg.LinAlgError):
                    outside = mid
                else:
                    inside, r = mid, r_mid
            return inside, r

        def objective(x):
            valid, r = model_at_trial(x)
            jac = _jacobian(residual, valid, bounds)
            r = r + jac @ (x - valid)
            return 0.5 * (r @ r) / scale, (jac.T @ r) / scale

        result = optimize.minimize(
            objective,
            initial,
            jac=True,
            method="SLSQP",
            bounds=optimize.Bounds(lo, hi),
            constraints=constraints,
            options={"ftol": 1e-11, "maxiter": 2000},
        )
        if not result.success:
            raise RuntimeError(f"constrained DERIVID: {result.message}")
        valid, result.fun = model_at_trial(result.x)
        if not np.allclose(result.x, valid, rtol=1e-9, atol=1e-10):
            raise RuntimeError("constrained solution lies outside the model domain")
        result.x = valid
        active = []
        for entry in constraints:
            value = entry["fun"](result.x)
            equality = entry["type"] == "eq"
            if (abs(value) if equality else -value) > 1e-7:
                raise RuntimeError("constrained solution violates a model relation")
            if equality or value <= 1e-7:
                active.extend(_jacobian(entry["fun"], result.x, bounds))
        result.cost = 0.5 * (result.fun @ result.fun)
        result.jac = _jacobian(residual, result.x, bounds)
        if active:
            for i in np.flatnonzero((result.x - lo <= 1e-8) | (hi - result.x <= 1e-8)):
                active.append(np.eye(len(initial))[i])
            result.tangent = linalg.null_space(np.array(active))
        return result
    result = optimize.least_squares(residual, initial, bounds=bounds, max_nfev=4000)
    if not result.success:
        raise RuntimeError(result.message)
    return result


def navfit(
    observation,
    numerator,
    denominator,
    delay=0.0,
    fit_delay=True,
    phase_scale=7.0,
    *,
    fixed_numerator=(),
    fixed_denominator=(),
):
    """Fit real polynomial coefficients, monic denominator, and optional input delay."""
    num, den = np.asarray(numerator, float), np.asarray(denominator, float)
    if (
        num.ndim != 1
        or den.ndim != 1
        or not num.size
        or not den.size
        or den[0] == 0
        or delay < 0
        or phase_scale <= 0
        or not np.all(np.isfinite(np.r_[num, den, delay, phase_scale]))
    ):
        raise ValueError("invalid transfer function or phase scale")
    num, den = num / den[0], den / den[0]

    def free_indices(values, fixed):
        if any(
            not isinstance(j, (int, np.integer)) or not 0 <= j < len(values)
            for j in fixed
        ):
            raise ValueError("fixed coefficient index outside polynomial")
        return [j for j in range(len(values)) if j not in fixed]

    ni = free_indices(num, fixed_numerator)
    di = free_indices(den, [0, *fixed_denominator])
    initial = np.r_[num[ni], den[di]]
    if fit_delay:
        initial = np.r_[initial, delay]
    bounds = np.full(initial.size, -np.inf)
    if fit_delay:
        bounds[-1] = 0

    def unpack(parameters):
        n, d = num.copy(), den.copy()
        n[ni] = parameters[: len(ni)]
        d[di] = parameters[len(ni) : len(ni) + len(di)]
        return n, d, parameters[-1] if fit_delay else delay

    s = 1j * observation.omega

    def residual(parameters):
        n, d, tau = unpack(parameters)
        model = np.polyval(n, s) / np.polyval(d, s) * np.exp(-tau * s)
        return _residual(model, observation, phase_scale)

    result = _fit(residual, initial, (bounds, np.inf))
    n, d, tau = unpack(result.x)
    return {"numerator": n.tolist(), "denominator": d.tolist(), "delay": float(tau)}


@dataclass
class StateSpace:
    """M xdot = F x + G u, y = H x + D u. Tau delays each transfer path."""

    F: np.ndarray
    G: np.ndarray
    H: np.ndarray
    D: np.ndarray
    M: np.ndarray = None
    Tau: np.ndarray = None
    Hdot: np.ndarray = None
    sensors: list = None

    def __post_init__(self):
        for name in ("F", "G", "H", "D"):
            setattr(self, name, np.asarray(getattr(self, name), float))
        n = len(self.F)
        self.M = np.eye(n) if self.M is None else np.asarray(self.M, float)
        self.Tau = (
            np.zeros_like(self.D) if self.Tau is None else np.asarray(self.Tau, float)
        )
        self.Hdot = (
            np.zeros_like(self.H) if self.Hdot is None else np.asarray(self.Hdot, float)
        )
        if (
            self.Hdot.shape != self.H.shape
            or self.F.shape != (n, n)
            or self.M.shape != (n, n)
            or self.G.ndim != 2
            or self.H.ndim != 2
            or self.G.shape[0] != n
            or self.H.shape[1] != n
            or self.D.shape != (len(self.H), self.G.shape[1])
            or self.Tau.shape != self.D.shape
            or np.any(self.Tau < 0)
            or not all(np.all(np.isfinite(getattr(self, k))) for k in self.matrix_names)
        ):
            raise ValueError("inconsistent state-space dimensions or negative delay")

        self.sensors = Sensors(
            [] if self.sensors is None else self.sensors, self.D.shape
        )

    matrix_names = ("M", "F", "G", "H", "Hdot", "D", "Tau")

    def to_dict(self):
        model = {key: getattr(self, key).tolist() for key in self.matrix_names}
        if self.sensors.filters:
            model["sensors"] = self.sensors.records()
        return model

    def select_outputs(self, indices):
        """Select or reorder observers for a verification record with fewer sensors."""
        idx = np.asarray(indices)
        if (
            idx.ndim != 1
            or not idx.size
            or not np.issubdtype(idx.dtype, np.integer)
            or np.any(idx < 0)
            or np.any(idx >= len(self.H))
            or len(set(idx)) != len(idx)
        ):
            raise ValueError(
                "model_outputs must contain unique in-range observer indices"
            )
        return StateSpace(
            self.F,
            self.G,
            self.H[idx],
            self.D[idx],
            self.M,
            self.Tau[idx],
            self.Hdot[idx],
            [
                dict(r, output=list(indices).index(r["output"]))
                for r in self.sensors.records()
                if r["output"] in idx
            ],
        )

    def frequency(self, omega):
        s = 1j * np.asarray(omega)[:, None, None]
        transfer = (
            (self.H + s * self.Hdot)
            @ np.linalg.solve(
                s * self.M - self.F, np.broadcast_to(self.G, (len(s), *self.G.shape))
            )
            + self.D
        ) * np.exp(-s * self.Tau)
        if self.sensors.filters:
            for o, i in np.ndindex(self.D.shape):
                transfer[:, o, i] *= self.sensors.path(o, i).frequency(s[:, 0, 0])
        return transfer


def model_observation(model, band, points=50, output=0, control=0):
    """Sample one transfer path of a polynomial or descriptor model for NAVFIT."""
    if (
        not isinstance(points, int)
        or points < 2
        or len(band) != 2
        or not 0 < band[0] < band[1]
        or not np.isfinite(band).all()
    ):
        raise ValueError(
            "model reduction needs a finite positive band and at least two grid points"
        )
    w = np.geomspace(*band, points)
    if "numerator" in model:
        if output != 0 or control != 0:
            raise ValueError("a transfer-function source has only one path")
        s = 1j * w
        h = (
            np.polyval(model["numerator"], s)
            / np.polyval(model["denominator"], s)
            * np.exp(-model.get("delay", 0) * s)
        )
    else:
        ss = StateSpace(**model.get("model", model))
        if not 0 <= output < len(ss.H) or not 0 <= control < ss.G.shape[1]:
            raise ValueError("source model input or observer out of range")
        h = ss.frequency(w)[:, output, control]
    return Observation(w, h, 1.0, output, control)


def derivid(
    build_model,
    observations,
    initial,
    bounds=(-np.inf, np.inf),
    phase_scale=DERIVID_PHASE_SCALE,
    *,
    constraints=(),
):
    """Minimize the mean CIFER cost over the selected response paths.

    SciPy's result.cost is one half the squared residual norm. The residuals
    below include sqrt(2), so result.cost equals the reported mean path cost.
    Pass a ModelConstraints object to enforce its scalar relations. Use its
    values(vector) method in build_model to resolve named derived coefficients.
    """
    if not observations or not np.isfinite(phase_scale) or phase_scale <= 0:
        raise ValueError("positive phase scale and observations required")

    def residual(parameters):
        model = build_model(parameters)
        errors = []
        for obs in observations:
            if (
                not 0 <= obs.output < len(model.H)
                or not 0 <= obs.control < model.G.shape[1]
            ):
                raise ValueError("observation input or output index out of range")
            predicted = model.frequency(obs.omega)[:, obs.output, obs.control]
            scale = np.sqrt(40 / (len(observations) * len(obs.omega)))
            errors.append(scale * _residual(predicted, obs, phase_scale))
        return np.concatenate(errors)

    if isinstance(constraints, ModelConstraints):
        constraints = constraints.scipy_constraints(
            constraints.names, lambda x: x, initial
        )
    return _fit(residual, initial, bounds, constraints)


def fit_diagnostics(fit, parameters, observations):
    """Curvature of the normalized DERIVID objective using its Gauss-Newton Hessian."""
    tangent = fit.get("tangent")
    feasible_jac = fit.jac if tangent is None else fit.jac @ tangent
    rank = int(np.linalg.matrix_rank(feasible_jac)) if feasible_jac.size else 0
    norms = np.linalg.norm(fit.jac, axis=0)
    inverse = np.linalg.pinv(feasible_jac) if rank == feasible_jac.shape[1] else None
    if tangent is not None:
        if inverse is not None:
            inverse = tangent @ inverse
        # Change each parameter by one unit along the smallest feasible local
        # displacement. The projector accounts for coupled parameters.
        projection = tangent @ tangent.T
        movable = projection.diagonal() > 1e-12
        norms = np.zeros(len(parameters))
        norms[movable] = (
            np.linalg.norm(fit.jac @ projection[:, movable], axis=0)
            / projection.diagonal()[movable]
        )
    curvature = {}
    for j, name in enumerate(parameters):
        value = abs(fit.x[j])
        insensitivity = float(1 / norms[j]) if norms[j] else None
        cr = float(np.linalg.norm(inverse[j])) if inverse is not None else None
        curvature[name] = {
            "insensitivity": insensitivity,
            "cr_bound": cr,
            "insensitivity_percent": 100 * insensitivity / value
            if value and insensitivity is not None
            else None,
            "cr_percent": 100 * cr / value if value and cr is not None else None,
        }
    costs = []
    start = 0
    for o in observations:
        end = start + 2 * len(o.omega)
        r = fit.fun[start:end]
        costs.append(
            {
                "output": o.output,
                "control": o.control,
                "points": len(o.omega),
                "cost": float(0.5 * len(observations) * (r @ r)),
            }
        )
        start = end
    errors = None
    if parameters and inverse is not None and fit.fun.size > rank:
        sigma = np.sqrt(2 * fit.cost / (fit.fun.size - rank))
        errors = dict(zip(parameters, sigma * np.linalg.norm(inverse, axis=1)))
    return {
        "rank": rank,
        "parameter_accuracy": curvature,
        "response_costs": costs,
        "local_standard_errors": errors,
    }


def _weights(weights, n):
    weights = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    if (
        weights.shape != (n,)
        or not np.all(np.isfinite(weights))
        or np.any(weights <= 0)
    ):
        raise ValueError(
            "one finite positive VERIFY scale factor required per observer"
        )
    return weights


def verification_metrics(measured, prediction, weights=None):
    """Weighted Jrms and Theil inequality coefficient over all samples and observers."""
    y, p = np.asarray(measured, float), np.asarray(prediction, float)
    if (
        y.ndim != 2
        or y.shape != p.shape
        or not y.size
        or not np.isfinite(y).all()
        or not np.isfinite(p).all()
    ):
        raise ValueError("expected matching, finite sample-by-observer arrays")
    w = _weights(weights, y.shape[1])
    error = np.linalg.norm((y - p) * w)
    denom = np.linalg.norm(y * w) + np.linalg.norm(p * w)
    return {
        "jrms": float(error / np.sqrt(y.size)),
        "tic": float(error / denom) if denom else None,
    }


def _forced_response(system, control, t, dt, delays):
    a, b, c, d = system
    prediction = np.zeros((len(t), len(c)))
    _, forced, states = signal.lsim((a, b, c, d), control, t)
    forced = np.reshape(forced, (len(t), len(c)))
    states = states.reshape(len(t), len(a))
    # Propagate inside the sample interval at which the delayed response
    # is observed. Even for linear input, the state is generally curved.
    generator = np.zeros((len(a) + 2, len(a) + 2))
    generator[:-2, :-2] = a
    generator[:-2, -2] = b[:, 0]
    generator[-2, -1] = 1
    for delay in np.unique(delays):
        observers = delays == delay
        samples = delay / dt
        if samples > len(t) - 1 + 1e-12:
            continue
        nearest = round(samples)
        if abs(samples - nearest) < 1e-12:
            prediction[nearest:, observers] += forced[: len(t) - nearest, observers]
            continue
        start = int(np.ceil(samples))
        step = (start - samples) * dt
        count = len(t) - start
        transition = linalg.expm(step * generator)
        slope = np.diff(control[: count + 1]) / dt
        state = (
            states[:count] @ transition[:-2, :-2].T
            + control[:count, None] * transition[:-2, -2]
            + slope[:, None] * transition[:-2, -1]
        )
        shifted_input = control[:count] + step * slope
        prediction[start:, observers] += (
            state @ c[observers].T + shifted_input[:, None] * d[observers, 0]
        )
    return prediction


def verify(model, history, inputs, outputs, initial_state=None):
    """First-order-hold forced response. Prehistory of input perturbations is zero."""
    t = np.arange(len(history.data)) * history.dt
    u, measured = history.channels(inputs), history.channels(outputs)
    if (len(outputs), len(inputs)) != model.D.shape:
        raise ValueError("channel and model dimensions disagree")
    a, b = np.linalg.solve(model.M, model.F), np.linalg.solve(model.M, model.G)
    c, d = model.H + model.Hdot @ a, model.D + model.Hdot @ b
    prediction = np.zeros_like(measured)
    for i in range(len(inputs)):
        system = instrumented_system(
            a, b[:, i : i + 1], c, d[:, i : i + 1], model.sensors.column(i)
        )
        prediction += _forced_response(system, u[:, i], t, history.dt, model.Tau[:, i])
    if initial_state is not None:
        initial_state = np.asarray(initial_state, float)
        if initial_state.shape != (len(a),) or not np.isfinite(initial_state).all():
            raise ValueError("expected one finite initial value per physical state")
    if initial_state is not None and np.any(initial_state):
        system = instrumented_system(
            a,
            np.zeros((len(a), 1)),
            c,
            np.zeros((len(c), 1)),
            model.sensors.column(None),
        )
        x0 = np.pad(initial_state, (0, len(system[0]) - len(a)))
        _, free, _ = signal.lsim(system, 0, t, X0=x0)
        prediction += np.reshape(free, prediction.shape)
    return prediction, np.sqrt(np.mean((prediction - measured) ** 2, axis=0))


def verify_biases(
    model,
    history,
    inputs,
    outputs,
    *,
    initial_states=(),
    state_biases=(),
    output_biases=(),
    weights=None,
):
    """Estimate selected initial states and constant biases by linear least squares.

    State biases are additive terms on the right of M xdot = F x + G u.
    Returned RMSE includes the fitted corrections.
    """
    measured = history.channels(outputs)
    base, _ = verify(model, history, inputs, outputs)
    t = np.arange(len(measured)) * history.dt
    a = np.linalg.solve(model.M, model.F)
    c = model.H + model.Hdot @ a
    basis, labels = [], []
    for group, indices in [
        ("x0", initial_states),
        ("state_bias", state_biases),
        ("output_bias", output_biases),
    ]:
        size = len(model.H) if group == "output_bias" else len(a)
        for i in indices:
            if not 0 <= i < size or (group, i) in labels:
                raise ValueError(f"invalid {group} index {i}")
            unit = np.eye(size)[i]
            if group == "output_bias":
                column = np.broadcast_to(unit, measured.shape)
            else:
                b = np.linalg.solve(model.M, unit)[:, None]
                if group == "x0":
                    b = np.zeros_like(b)
                system = instrumented_system(
                    a, b, c, model.Hdot @ b, model.sensors.column(None)
                )
                x0 = np.pad(unit, (0, len(system[0]) - len(a)))
                _, y, _ = signal.lsim(
                    system,
                    np.ones(len(t)) if group == "state_bias" else 0,
                    t,
                    X0=x0 if group == "x0" else None,
                )
                column = y.reshape(measured.shape)
            basis.append(column.ravel())
            labels.append((group, i))
    if not basis:
        raise ValueError("select at least one bias or initial state")
    design = np.column_stack(basis)
    w = _weights(weights, measured.shape[1])
    scales = np.broadcast_to(w, measured.shape).ravel()
    fit, _, rank, _ = np.linalg.lstsq(
        design * scales[:, None], ((measured - base) * w).ravel(), rcond=None
    )
    if rank != len(labels):
        raise ValueError("selected biases cannot be identified independently")
    prediction = base + (design @ fit).reshape(measured.shape)
    return (
        prediction,
        np.sqrt(np.mean((prediction - measured) ** 2, axis=0)),
        {f"{group}[{i}]": float(value) for (group, i), value in zip(labels, fit)},
    )


def reduce_derivatives(
    build_model,
    observations,
    names,
    initial,
    bounds,
    phase_scale,
    reduction=None,
    constraints=None,
):
    """Sequentially fix eligible derivatives and refit against the original cost budget."""
    names = list(names)
    seed = np.asarray(initial, float)
    if seed.shape != (len(names),) or len(set(names)) != len(names):
        raise ValueError("each model parameter needs one unique name and initial value")
    lower, upper = (np.broadcast_to(a, seed.shape) for a in bounds)
    if np.isnan(lower).any() or np.isnan(upper).any() or np.any(lower > upper):
        raise ValueError("invalid parameter bounds")
    if not np.isfinite(seed).all() or np.any(seed < lower) or np.any(seed > upper):
        raise ValueError("initial parameters outside bounds")
    options = reduction or {}
    candidates = options.get("candidates", {})
    limit = float(options.get("insensitivity_percent", 10.0))
    budget = float(options.get("max_cost_increase", 0.0))
    if (
        not np.isfinite([budget, limit]).all()
        or min(budget, limit) < 0
        or not candidates.keys() <= set(names)
    ):
        raise ValueError("invalid structure reduction settings")
    for name, value in candidates.items():
        j = names.index(name)
        if not np.isfinite(value) or not lower[j] <= value <= upper[j]:
            raise ValueError(f"fixed value outside parameter bounds for {name}")

    def solve(fixed, start):
        free = [j for j, n in enumerate(names) if n not in fixed]
        values = start.copy()
        for j, n in enumerate(names):
            if n in fixed:
                values[j] = fixed[n]

        active = [names[j] for j in free]

        def expand(x):
            full = values.copy()
            full[free] = x
            return full

        def build(x):
            return build_model(expand(x))

        relations = (
            constraints.scipy_constraints(active, expand, values[free])
            if constraints
            else ()
        )

        fit = derivid(
            build,
            observations,
            values[free],
            (lower[free], upper[free]),
            phase_scale,
            constraints=relations,
        )
        values[free] = fit.x
        return fit, values, fit_diagnostics(fit, active, observations)

    fixed = {n: float(lower[j]) for j, n in enumerate(names) if lower[j] == upper[j]}
    steps = []
    fit, values, diagnostics = solve(fixed, seed)
    ceiling = fit.cost + budget
    while candidates.keys() - fixed.keys():

        def insensitivity(
            n, accuracy=diagnostics["parameter_accuracy"], constrained="tangent" in fit
        ):
            if constrained and accuracy[n]["cr_bound"] == 0:
                return 0.0
            v = accuracy[n]["insensitivity_percent"]
            return np.inf if v is None else v

        eligible = sorted(
            (n for n in candidates if n not in fixed and insensitivity(n) > limit),
            key=insensitivity,
            reverse=True,
        )
        for name in eligible:
            trial_fixed = fixed | {name: candidates[name]}
            step = {
                "parameter": name,
                "fixed_value": candidates[name],
                "previous_cost": float(fit.cost),
            }
            try:
                trial = solve(trial_fixed, values)
                accepted = trial[0].cost <= ceiling
                step.update(accepted=bool(accepted), trial_cost=float(trial[0].cost))
            except (np.linalg.LinAlgError, RuntimeError, ValueError) as exc:
                accepted = False
                step.update(accepted=False, reason=str(exc))
            steps.append(step)
            if accepted:
                fit, values, diagnostics = trial
                fixed = trial_fixed
                break
        else:
            break
    return fit, values, diagnostics, fixed, steps
