"""Utilities for creating Monaco simulations from model factories.

This module provides functions for creating Monaco simulations from model factory
functions and parameter dictionaries. It handles setting up the simulation with
appropriate input variables, constants, and processing functions.

Functions:
    sim_factory: Create a Monte Carlo simulation from a model factory and parameters
"""

from collections.abc import Callable, Mapping
from functools import partial
from typing import Any

from monaco import Sim, SimFunctions

from .params_to_sim import (
    InVarSpec,
    case_vals_to_dict,
    output_to_case,
    params_to_model,
    params_to_sim,
    title_case,
)


def sim_factory(  # noqa: PLR0913
    name: str,
    model_factory: Callable[..., Callable[..., Mapping[str, Any]]],
    factory_vars: Mapping[str, Any],
    invars: Mapping[str, InVarSpec],
    ndraws: int,
    *,
    seed: int | None = None,
    verbose: bool = True,
    debug: bool = False,
    name_transform: Callable[[str], str] = title_case,
    **sim_kwargs: Any,  # noqa: ANN401
) -> Sim:
    """Create a Monte Carlo simulation from a model factory and parameters.

    Args:
        name: Name of the simulation
        model_factory: Factory function that creates the model
        factory_vars: Dictionary of variables to pass to model factory
        invars: Dictionary mapping input names to distribution parameters
        ndraws: Number of Monte Carlo draws to simulate
        seed: Random seed for reproducible simulations. Defaults to Monaco's
            default seed when omitted.
        verbose: Whether to print simulation progress
        debug: Whether to run in debug mode
        name_transform: Callable applied to each output name before it is added
            to a case. Defaults to title casing ("time_savings" ->
            "Time_Savings"); pass ``str`` to keep output names unchanged.
        **sim_kwargs: Additional keyword arguments passed through to
            ``monaco.Sim`` (e.g. ``firstcaseismedian``, ``samplemethod``,
            ``singlethreaded``, ``savesimdata``, ``savecasedata``,
            ``resultsdir``).

    Returns:
        Configured Monaco Sim object ready to run simulations

    The factory_vars dict contains parameters needed to construct the model.
    The invars dict specifies the input distributions and parameters for the
    simulation.

    """
    model = params_to_model(model_factory, factory_vars)
    if seed is not None:
        sim_kwargs["seed"] = seed
    sim = Sim(
        name=name,
        ndraws=ndraws,
        fcns={
            SimFunctions.PREPROCESS: case_vals_to_dict,
            SimFunctions.RUN: lambda params: (model(**params),),
            SimFunctions.POSTPROCESS: partial(
                output_to_case,
                name_transform=name_transform,
            ),
        },
        debug=debug,
        verbose=verbose,
        **sim_kwargs,
    )
    params_to_sim(sim, invars)
    return sim
