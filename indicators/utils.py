"""Utilities for parameter grid generation and constraint checking."""

import logging
import math
import operator
import re
from itertools import product
from typing import Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


def _compute_log_n_points(rmin, rmax):
    """n = ceil(1 + log(max/min) / log(1.5)) — ensures τ ≤ 20%."""
    if rmin <= 0 or rmax <= rmin:
        return 2
    return max(2, math.ceil(1 + math.log(rmax / rmin) / math.log(1.5)))


def is_log_spaced(spec: Dict) -> bool:
    """Return True if parameter spec uses log-scale spacing.

    Matches _resolve_param_values decision tree:
    1. Explicit: scale == "log"
    2. Explicit: "n_points" key present
    3. Auto-detect: integer type, no explicit "step", min > 0, max/min >= 3.0
    """
    if spec.get("type") == "boolean":
        return False
    if spec.get("scale") == "log" or "n_points" in spec:
        return True
    if "step" in spec:
        return False
    rmin = spec.get("min", 0)
    rmax = spec.get("max", 0)
    ratio = rmax / rmin if rmin > 0 else 0
    return spec.get("type") == "integer" and rmin > 0 and ratio >= 3.0


def _resolve_param_values(param_name, spec):
    """Resolve a single parameter spec into a list of values.

    Decision tree:
    1. type: boolean → values list
    2. Explicit n_points OR scale: log → log stepping (backward compat)
    3. Explicit step → uniform stepping
    4. Neither → auto-detect: log if integer + min>0 + max/min>=3, else error
    """
    if spec.get("type") == "boolean":
        return spec.get("values", [True, False])

    rmin = spec["min"]
    rmax = spec["max"]

    if is_log_spaced(spec):
        n = spec.get("n_points") or _compute_log_n_points(rmin, rmax)
        if n <= 1 or rmin == rmax:
            vals = [rmin]
        else:
            vals = [rmin * (rmax / rmin) ** (k / (n - 1)) for k in range(n)]
        if spec.get("type") == "float":
            return [round(v, 4) for v in vals]
        return sorted(set(int(round(v)) for v in vals))

    if "step" in spec:
        step = spec["step"]
        if spec.get("type") == "float" or isinstance(rmin, float):
            values = np.arange(rmin, rmax + step / 2, step)
            return [round(float(v), 10) for v in values]
        return list(range(rmin, rmax + 1, step))

    raise ValueError(
        f"Parameter '{param_name}' has no 'step' or 'n_points' and does not "
        f"qualify for auto-log (need integer type, min>0, max/min>=3.0). "
        f"Got type={spec.get('type')}, min={rmin}, max={rmax}."
    )


def generate_range_grid(param_name: str, range_min, range_max, step) -> List[Dict]:
    """Generate a list of parameter dicts for a single parameter over a range.

    range_max is inclusive. Integer params use range(), float params use np.arange
    with rounding.
    """
    if isinstance(range_min, float) or isinstance(range_max, float) or isinstance(step, float):
        # Float range with np.arange, inclusive of max
        values = np.arange(range_min, range_max + step / 2, step)
        values = [round(float(v), 10) for v in values]
    else:
        # Integer range, inclusive of max
        values = list(range(range_min, range_max + 1, step))

    return [{param_name: v} for v in values]


_OPERATORS = {
    "<": operator.lt,
    ">": operator.gt,
    "<=": operator.le,
    ">=": operator.ge,
    "==": operator.eq,
    "!=": operator.ne,
}

_CONSTRAINT_RE = re.compile(r"^\s*(\w+)\s*(<=|>=|!=|==|<|>)\s*(\w+)\s*$")


def check_constraint(params: Dict, constraint: str) -> bool:
    """Check a single constraint against parameter values.

    Parses constraints like "ema1 < ema2" using regex — no eval().
    Tokens are resolved as parameter names first, then numeric literals.

    Supports: <, >, <=, >=, ==, !=
    """
    match = _CONSTRAINT_RE.match(constraint)
    if not match:
        raise ValueError(f"Invalid constraint format: '{constraint}'")

    left_token, op_str, right_token = match.groups()
    op_func = _OPERATORS[op_str]

    left_val = _resolve_token(left_token, params)
    right_val = _resolve_token(right_token, params)

    return op_func(left_val, right_val)


def _resolve_token(token: str, params: Dict):
    """Resolve a token as a parameter name or numeric literal."""
    if token in params:
        return params[token]
    try:
        return int(token)
    except ValueError:
        pass
    try:
        return float(token)
    except ValueError:
        raise ValueError(f"Cannot resolve token '{token}': not a parameter name or numeric literal")


def filter_by_constraints(param_grid: List[Dict], constraints: List[str]) -> List[Dict]:
    """Filter parameter grid by all constraints (AND logic).

    Matches notebook pattern: if ema1 < ema2 and ema1 < ema3
    """
    if not constraints:
        return param_grid
    return [p for p in param_grid if all(check_constraint(p, c) for c in constraints)]


def build_parameter_grid(
    param_ranges: Dict,
    constraints: Optional[List[str]] = None,
) -> List[Dict]:
    """Build cartesian product parameter grid from YAML-style range definitions.

    Each key in param_ranges maps to a dict with either:
      - {min, max, step, type} for numeric ranges
      - {min, max, n_points, scale, type} for log-spaced ranges
      - {min, max, type: integer} for auto-detected log stepping (min>0, max/min>=3)
      - {type: "boolean", values: [true, false]} for boolean params

    Applies constraints after building the full grid.
    """
    per_param_values = {}
    for param_name, spec in param_ranges.items():
        per_param_values[param_name] = _resolve_param_values(param_name, spec)

    # Build cartesian product
    param_names = list(per_param_values.keys())
    value_lists = [per_param_values[n] for n in param_names]

    grid = [dict(zip(param_names, combo)) for combo in product(*value_lists)]

    if constraints:
        grid = filter_by_constraints(grid, constraints)

    return grid


# Mutually exclusive indicator groups.
# Indicators within the same set must never appear in the same combo.
EXCLUSIVE_GROUPS: List[frozenset] = [
    frozenset({"donchian", "supertrend"}),
]


def is_valid_indicator_combo(
    indicator_names,
    exclusive_groups=None,
):
    """Return False if any two indicators in the combo share an exclusion group."""
    if exclusive_groups is None:
        exclusive_groups = EXCLUSIVE_GROUPS
    names_set = set(indicator_names)
    for group in exclusive_groups:
        if len(names_set & group) >= 2:
            return False
    return True


def filter_valid_combos(items, combo_size, name_fn=None, exclusive_groups=None):
    """Yield combinations that pass the mutual-exclusion check."""
    from itertools import combinations
    if exclusive_groups is None:
        exclusive_groups = EXCLUSIVE_GROUPS
    for combo in combinations(items, combo_size):
        names = [name_fn(item) for item in combo] if name_fn else list(combo)
        if is_valid_indicator_combo(names, exclusive_groups):
            yield combo
