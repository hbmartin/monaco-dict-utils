"""Utilities for converting parameter dictionaries to Monaco simulations.

This module provides functions for converting parameter dictionaries into Monaco
simulation objects. It handles mapping distribution parameters, constant values,
and model outputs between dictionary and Monaco formats.

Functions:
    params_to_sim: Add input variables and constants to a simulation
    params_to_model: Create a model from factory function and parameters
    case_vals_to_dict: Convert case values to a parameter dictionary
    output_to_case: Convert model output to a Case object
    title_case: Default output name transform ("time_savings" -> "Time_Savings")
"""

import re
from collections.abc import Callable, Mapping
from typing import Any, NotRequired, TypedDict, cast

import scipy.stats
from monaco import Case, Sim
from scipy.stats import rv_continuous, rv_discrete

_CONST = "_constant"


class InVarSpec(TypedDict):
    """Specification of a single simulation input variable.

    Attributes:
        dist: A scipy.stats distribution, the name of one (e.g. ``"uniform"``),
            or the special value ``"_constant"`` for constant inputs.
        params: For distributions, a mapping of distribution keyword arguments.
            For constants, either a single value or a mapping of names to values.
            Values may be plain numbers or objects carrying a ``.value``
            attribute (e.g. marimo UI elements).
        nummap: Optional mapping from drawn numbers to nonnumeric values,
            passed through to ``Sim.addInVar``.
        seed: Optional per-variable random seed, passed through to
            ``Sim.addInVar``.

    """

    dist: str | rv_continuous | rv_discrete
    params: Mapping[str, Any] | Any
    nummap: NotRequired[dict[float, Any] | None]
    seed: NotRequired[int | None]


class InvalidInVarSpecError(ValueError):
    """Raised when an entry in the invars dictionary is malformed."""

    def __init__(self, name: str, reason: str) -> None:
        """Store the offending variable name and the reason it is invalid."""
        super().__init__(
            f"Invalid invar spec for {name!r}: {reason}. Expected a dict like "
            "{'dist': 'uniform', 'params': {'loc': 0, 'scale': 1}} or "
            "{'dist': '_constant', 'params': 5}.",
        )


class UnknownDistributionError(ValueError):
    """Raised when a distribution name cannot be resolved via scipy.stats."""

    def __init__(self, dist: str) -> None:
        """Store the unresolvable distribution name."""
        super().__init__(
            f"Unknown distribution {dist!r}: not a distribution in scipy.stats. "
            "Pass a valid scipy.stats distribution name (e.g. 'uniform', 'norm') "
            "or a scipy.stats distribution object.",
        )


class DuplicateKeyError(ValueError):
    """Raised when two names normalize to the same parameter key."""

    def __init__(self, key: str, names: list[str]) -> None:
        """Store the colliding normalized key and the original names."""
        super().__init__(
            f"Names {names!r} all normalize to the same parameter key {key!r}. "
            "Rename them so they remain distinct after normalization.",
        )


def _key(k: str) -> str:
    return re.sub(r"\s+", "_", re.sub(r"[^a-zA-Z0-9\s_]", "", k).strip()).lower()


def _unwrap(v: object) -> Any:  # noqa: ANN401
    """Return ``v.value`` for value-carrying objects (e.g. marimo UI elements).

    Plain values are returned unchanged, so specs can mix UI elements and
    literal numbers freely.
    """
    return v.value if hasattr(v, "value") else v


def _resolve_dist(
    dist: str | rv_continuous | rv_discrete,
) -> rv_continuous | rv_discrete:
    """Resolve a distribution name to a scipy.stats distribution object."""
    if isinstance(dist, str):
        resolved = getattr(scipy.stats, dist, None)
        if isinstance(resolved, rv_continuous) or isinstance(resolved, rv_discrete):  # noqa: SIM101
            return resolved
        raise UnknownDistributionError(dist)
    return dist


def _check_collisions(names: list[str]) -> None:
    """Raise DuplicateKeyError if any names normalize to the same key."""
    by_key: dict[str, list[str]] = {}
    for name in names:
        by_key.setdefault(_key(name), []).append(name)
    for key, originals in by_key.items():
        if len(originals) > 1:
            raise DuplicateKeyError(key, originals)


def _validate_invar(name: str, details: object) -> Mapping[str, Any]:
    if not isinstance(details, Mapping):
        raise InvalidInVarSpecError(
            name,
            f"expected a dict, got {type(details).__name__}",
        )
    spec = cast("Mapping[str, Any]", details)
    if "dist" not in spec:
        raise InvalidInVarSpecError(name, "missing required key 'dist'")
    if "params" not in spec:
        raise InvalidInVarSpecError(name, "missing required key 'params'")
    if spec["dist"] != _CONST and not isinstance(spec["params"], Mapping):
        raise InvalidInVarSpecError(
            name,
            "'params' must be a mapping of distribution kwargs, got "
            f"{type(spec['params']).__name__}",
        )
    return spec


def params_to_sim(sim: Sim, invars: Mapping[str, InVarSpec]) -> Sim:
    """Add input variables and constants to a simulation.

    Args:
        sim: A Monaco Sim object to add inputs to
        invars: Dictionary mapping input names to distribution parameters

    Returns:
        The modified Sim object with inputs added

    Raises:
        InvalidInVarSpecError: If an entry is not a dict or is missing keys.
        UnknownDistributionError: If a distribution name is not in scipy.stats.
        DuplicateKeyError: If two input names normalize to the same key.

    The invars dictionary should contain entries mapping parameter names to either:
    1. Distribution specifications with 'dist' and 'params' keys, where 'dist'
       is a scipy.stats distribution or the name of one (e.g. 'uniform')
    2. Constant values with 'dist' set to '_constant'

    For distributions, the 'params' key should contain keyword arguments for the
    distribution. For constants, 'params' can be a single value or a dictionary
    of parameter values. Values may be plain numbers or objects with a ``.value``
    attribute (e.g. marimo UI elements). Optional 'nummap' and 'seed' keys are
    passed through to ``Sim.addInVar``.

    Example:
        invars = {
            'x': {'dist': 'uniform', 'params': {'loc': 0, 'scale': 1}},
            'y': {'dist': '_constant', 'params': 5}
        }

    """
    names: list[str] = []
    for name, raw in invars.items():
        details = _validate_invar(name, raw)
        params = details["params"]
        if details["dist"] != _CONST:
            names.append(name)
            extra_kwargs: dict[str, Any] = {
                k: details[k] for k in ("nummap", "seed") if details.get(k) is not None
            }
            sim.addInVar(
                name=name,
                dist=_resolve_dist(details["dist"]),
                distkwargs={k: _unwrap(v) for k, v in params.items()},
                **extra_kwargs,
            )
        elif isinstance(params, Mapping):
            for k, v in params.items():
                names.append(k)
                sim.addConstVal(name=k, val=_unwrap(v))
        else:
            names.append(name)
            sim.addConstVal(name=name, val=_unwrap(params))
    _check_collisions(names)
    return sim


def case_vals_to_dict(case: Case) -> tuple[dict[str, Any]]:
    """Convert case input values to a dictionary.

    Args:
        case: A Monaco Case object containing input values

    Returns:
        Tuple containing a dictionary mapping normalized parameter names to
        values. (Monaco preprocess functions must return a tuple of arguments
        for the run function.)

    Raises:
        DuplicateKeyError: If two names normalize to the same key, which would
            silently overwrite one value with another.

    The input values are normalized by converting to lowercase, removing special
    chars, and replacing spaces with underscores. Both input values and constant
    values from the case are included in the output dictionary.

    """
    merged = {_key(k): v.val for k, v in case.invals.items()} | {
        _key(k): v for k, v in case.constvals.items()
    }
    if len(merged) != len(case.invals) + len(case.constvals):
        _check_collisions([*case.invals, *case.constvals])
    return (merged,)


def title_case(k: str) -> str:
    """Transform an output name to title case ("time_savings" -> "Time_Savings")."""
    return "_".join(w.capitalize() for w in k.split("_"))


def output_to_case(
    case: Case,
    output: Mapping[str, Any],
    *,
    name_transform: Callable[[str], str] = title_case,
) -> None:
    """Add output values to a simulation case.

    Args:
        case: A Monaco Case object to add outputs to
        output: Dictionary of output values to add
        name_transform: Callable applied to each output key before it is added
            to the case. Defaults to :func:`title_case`; pass ``str`` (the
            identity for strings) to keep keys unchanged.

    """
    for k, v in output.items():
        case.addOutVal(name=name_transform(k), val=v)


def params_to_model(
    model_factory: Callable[..., Callable[..., Mapping[str, Any]]],
    factory_vars: Mapping[str, Any],
) -> Callable[..., Mapping[str, Any]]:
    """Convert model factory and parameters into a callable model.

    Args:
        model_factory: Factory function that creates the model
        factory_vars: Dictionary of variables to pass to model factory

    Returns:
        Configured model function ready to accept simulation parameters

    Raises:
        DuplicateKeyError: If two factory_vars names normalize to the same key.

    The factory_vars dict contains parameters needed to construct the model.
    Keys are normalized by converting to lowercase, removing special characters,
    and replacing spaces with underscores. Values may be plain values, objects
    with a ``.value`` attribute, or invar-style dicts with a 'params' key.

    """
    _check_collisions(list(factory_vars))
    return model_factory(
        **{
            _key(k): _unwrap(v["params"]) if isinstance(v, Mapping) else _unwrap(v)
            for k, v in factory_vars.items()
        },
    )
