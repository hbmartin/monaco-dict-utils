"""Utilities for extracting results from a run Monaco simulation.

Functions:
    outvals_to_dict: Convert simulation output values to a dictionary
    outvals_to_dataframe: Convert simulation output values to a pandas DataFrame
    outvals_summary: Compute summary statistics for each scalar output variable
    sim_correlations: Correlation matrix between all scalar in/out variables
"""

from typing import TYPE_CHECKING, Any

import numpy as np
from monaco import Sim

if TYPE_CHECKING:
    import pandas as pd


class PandasNotInstalledError(ImportError):
    """Raised when a pandas-backed helper is used without pandas installed."""

    def __init__(self) -> None:
        """Build the install-hint message."""
        super().__init__(
            "pandas is required for this function. Install it with "
            "'pip install monaco-dict-utils[pandas]' or 'uv add pandas'.",
        )


def _import_pandas() -> Any:  # noqa: ANN401
    try:
        import pandas as pd  # noqa: PLC0415
    except ImportError as exc:
        raise PandasNotInstalledError from exc
    return pd


def outvals_to_dict(sim: Sim) -> dict[str, np.ndarray]:
    """Convert simulation output values to a dictionary.

    Args:
        sim: A Monaco Sim object that has been run

    Returns:
        Dictionary mapping outvar name to the np array of the output values.

    """
    return {k: np.asarray(outvar.nums) for k, outvar in sim.outvars.items()}


def outvals_to_dataframe(sim: Sim) -> "pd.DataFrame":
    """Convert scalar simulation output values to a pandas DataFrame.

    Args:
        sim: A Monaco Sim object that has been run

    Returns:
        DataFrame with one column per scalar output variable and one row per
        simulation case.

    Raises:
        PandasNotInstalledError: If pandas is not installed.

    """
    pd = _import_pandas()
    return pd.DataFrame(
        {k: np.asarray(outvar.nums) for k, outvar in sim.scalarOutVars().items()},
    )


def outvals_summary(
    sim: Sim,
    percentiles: tuple[float, ...] = (5, 25, 50, 75, 95),
) -> dict[str, dict[str, float]]:
    """Compute summary statistics for each scalar output variable.

    Args:
        sim: A Monaco Sim object that has been run
        percentiles: Percentiles to include in the summary (0-100).

    Returns:
        Dictionary mapping outvar name to a dictionary of statistics with keys
        'mean', 'std', 'min', 'max', and 'p<percentile>' for each requested
        percentile.

    """
    summary: dict[str, dict[str, float]] = {}
    for k, outvar in sim.scalarOutVars().items():
        nums = np.asarray(outvar.nums, dtype=float)
        stats = {
            "mean": float(np.mean(nums)),
            "std": float(np.std(nums)),
            "min": float(np.min(nums)),
            "max": float(np.max(nums)),
        }
        for p in percentiles:
            stats[f"p{p:g}"] = float(np.percentile(nums, p))
        summary[k] = stats
    return summary


def sim_correlations(sim: Sim) -> tuple[np.ndarray, list[str]]:
    """Correlation matrix between all scalar input and output variables.

    Thin wrapper over ``Sim.corr()``.

    Args:
        sim: A Monaco Sim object that has been run

    Returns:
        Tuple of (correlation matrix, list of variable names). Row/column i of
        the matrix corresponds to name i in the list.

    """
    return sim.corr()
