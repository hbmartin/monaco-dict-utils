"""Monaco utilities for creating and running Monte Carlo simulations.

This module provides utilities for working with Monaco simulations, including:
- Creating simulations from model factories and parameters
- Converting simulation outputs to dictionaries, DataFrames, and summaries

Functions:
    sim_factory: Create a Monte Carlo simulation from a model and parameters
    params_to_sim: Add input variables and constants to an existing simulation
    params_to_model: Create a model from a factory function and parameters
    case_vals_to_dict: Convert case values to a parameter dictionary
    output_to_case: Add model output values to a simulation case
    title_case: Default output name transform
    outvals_to_dict: Convert simulation output values to a dictionary
    outvals_to_dataframe: Convert simulation output values to a pandas DataFrame
    outvals_summary: Compute summary statistics for each scalar output variable
    sim_correlations: Correlation matrix between all scalar in/out variables
"""

from .outputs import (
    PandasNotInstalledError,
    outvals_summary,
    outvals_to_dataframe,
    outvals_to_dict,
    sim_correlations,
)
from .params_to_sim import (
    DuplicateKeyError,
    InvalidInVarSpecError,
    InVarSpec,
    UnknownDistributionError,
    case_vals_to_dict,
    output_to_case,
    params_to_model,
    params_to_sim,
    title_case,
)
from .sim_factory import sim_factory

__all__ = [
    "DuplicateKeyError",
    "InVarSpec",
    "InvalidInVarSpecError",
    "PandasNotInstalledError",
    "UnknownDistributionError",
    "case_vals_to_dict",
    "output_to_case",
    "outvals_summary",
    "outvals_to_dataframe",
    "outvals_to_dict",
    "params_to_model",
    "params_to_sim",
    "sim_correlations",
    "sim_factory",
    "title_case",
]
