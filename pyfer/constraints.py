"""Named model equations and algebraic restrictions for DERIVID cases."""

import ast
import math
import operator
from graphlib import CycleError, TopologicalSorter

import numpy as np

_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: math.pow,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCTIONS = {
    name: getattr(math, name)
    for name in (
        "sqrt",
        "exp",
        "log",
        "log10",
        "sin",
        "cos",
        "tan",
        "asin",
        "acos",
        "atan",
        "atan2",
    )
}
_FUNCTIONS.update(abs=abs, min=min, max=max)


def _parse(source):
    if not isinstance(source, (int, float, str)) or isinstance(source, bool):
        raise TypeError(f"expected scalar constraint expression, got {source!r}")
    try:
        return ast.parse(str(source).strip().replace("^", "**"), mode="eval").body
    except SyntaxError as exc:
        raise ValueError(f"invalid constraint expression {source!r}") from exc


def _formula(node, names):
    if isinstance(node, ast.Constant) and type(node.value) in (float, int):
        value = float(node.value)
        if math.isfinite(value):
            return lambda mapping: value
    if isinstance(node, ast.Name):
        names.add(node.id)
        return operator.itemgetter(node.id)
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        op = _BINARY[type(node.op)]
        left, right = _formula(node.left, names), _formula(node.right, names)
        return lambda mapping: op(left(mapping), right(mapping))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        op = _UNARY[type(node.op)]
        arg = _formula(node.operand, names)
        return lambda mapping: op(arg(mapping))
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _FUNCTIONS
        and not node.keywords
    ):
        fn = _FUNCTIONS[node.func.id]
        args = [_formula(arg, names) for arg in node.args]
        return lambda mapping: fn(*(arg(mapping) for arg in args))
    raise ValueError("unsupported operation in constraint expression")


class ModelConstraints:
    """Resolve fixed, tied and derived parameters before building each trial model."""

    def __init__(self, parameters, definitions, relations):
        self.names = tuple(parameters)
        if not all(isinstance(name, str) and name for name in self.names):
            raise ValueError("model parameter names must be nonempty strings")
        if len(set(self.names)) != len(self.names):
            raise ValueError("duplicate independent parameter")
        if not isinstance(definitions, dict) or not isinstance(relations, list):
            raise TypeError("constraints must be an object and relations a list")
        known = set(self.names) | definitions.keys()
        if set(self.names) & definitions.keys():
            raise ValueError("a constrained parameter cannot also be independent")
        formulas, graph = {}, {}
        self.dependencies = {name: {name} for name in self.names}
        for name, source in definitions.items():
            refs = set()
            formulas[name] = _formula(_parse(source), refs)
            if refs - known:
                raise ValueError(
                    f"unknown parameters for {name}: {sorted(refs - known)}"
                )
            graph[name] = refs
        try:
            order = tuple(TopologicalSorter(graph).static_order())
        except CycleError as exc:
            raise ValueError(f"cyclic model constraints: {exc.args[-1]}") from exc
        self.equations = {name: formulas[name] for name in order if name in formulas}
        for name in self.equations:
            self.dependencies[name] = set().union(
                *(self.dependencies[r] for r in graph[name])
            )
        self.relations = []
        for source in relations:
            node = _parse(source)
            if not isinstance(node, ast.Compare):
                raise ValueError(f"expected ==, <= or >= in {source!r}")  # noqa: TRY004
            left = node.left
            for op, right in zip(node.ops, node.comparators):
                if type(op) not in (ast.Eq, ast.LtE, ast.GtE):
                    raise ValueError("relations support ==, <= and >=")
                a, b = (right, left) if isinstance(op, ast.LtE) else (left, right)
                refs = set()
                difference = _formula(ast.BinOp(a, ast.Sub(), b), refs)
                if refs - known:
                    raise ValueError(
                        f"unknown parameters in relation {source!r}: {sorted(refs - known)}"
                    )
                depends = set().union(*(self.dependencies[r] for r in refs))
                self.relations.append(
                    (
                        "eq" if isinstance(op, ast.Eq) else "ineq",
                        difference,
                        depends,
                        source,
                    )
                )
                left = right

    def values(self, vector):
        mapping = dict(zip(self.names, map(float, vector), strict=True))
        for name, formula in self.equations.items():
            try:
                value = formula(mapping)
                if not math.isfinite(value):
                    raise ValueError("nonfinite value")
            except (ValueError, ArithmeticError, TypeError) as exc:
                raise ValueError(
                    f"invalid value for constrained parameter {name}: {exc}"
                ) from exc
            mapping[name] = value
        return mapping

    def scipy_constraints(self, free, expand, start):
        """Drop constant satisfied relations when structure reduction fixes variables."""
        result = []
        for kind, rule, depends, source in self.relations:

            def evaluate(x, rule=rule, source=source):
                try:
                    value = rule(self.values(expand(x)))
                except (ArithmeticError, ValueError, TypeError) as exc:
                    raise ValueError(
                        f"invalid value in relation {source!r}: {exc}"
                    ) from exc
                if not np.isfinite(value):
                    raise ValueError("nonfinite constraint residual")
                return value

            if not depends.intersection(free):
                v = evaluate(start)
                if (abs(v) if kind == "eq" else -v) > 1e-8:
                    raise ValueError(f"fixed parameters violate {source!r}")
            else:
                result.append({"type": kind, "fun": evaluate})
        return result
