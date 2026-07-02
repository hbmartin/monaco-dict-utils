[![PyPI](https://img.shields.io/pypi/v/monaco-dict-utils.svg)](https://pypi.org/project/monaco-dict-utils/)
[![Lint and Typecheck](https://github.com/hbmartin/monaco-dict-utils/actions/workflows/lint.yml/badge.svg)](https://github.com/hbmartin/monaco-dict-utils/actions/workflows/lint.yml)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

# Monaco Dictionary Utils

A Python library for easily bootstrapping Monaco Monte Carlo simulations with a dictionary-based workflow.

[See example notebook here](https://github.com/hbmartin/ai-roi-mcm-npv-marimo/blob/main/ai_roi_mcm_npv.py), or the runnable scripts in [`examples/`](examples/).

## Overview

Monaco Dictionary Utils provides a simplified interface for creating and running Monte Carlo simulations using the [Monaco](https://github.com/scottshambaugh/monaco) framework. It streamlines the process of setting up simulations by allowing you to define model factories, input parameters, and distributions using dictionary-based configuration.

## Features

- **Dictionary-based configuration**: Define simulations using simple dictionary structures
- **Model factory support**: Create models from factory functions with configurable parameters
- **Input variable management**: Handle both probabilistic distributions and constants
- **String distribution names**: Use `"uniform"`, `"norm"`, or any scipy.stats distribution by name
- **UI-element friendly**: Values may be plain numbers or objects with a `.value` attribute (e.g. [marimo](https://marimo.io) UI elements)
- **Reproducibility**: Pass a `seed`, plus any other `monaco.Sim` keyword arguments
- **Output helpers**: Convert results to dictionaries, pandas DataFrames, summary statistics, and correlation matrices
- **Validation**: Clear errors for malformed specs, unknown distributions, and name collisions

## Installation

```bash
uv add monaco-dict-utils
# or, with the pandas-backed helpers:
uv add "monaco-dict-utils[pandas]"
```

## Requirements

- Python ≥ 3.12
- Monaco ≥ 0.16.0

## Quick Start

```python
from monaco_dict_utils import outvals_summary, outvals_to_dict, sim_factory

# Define your model factory
def my_model_factory(param1, param2):
    def model(x, y):
        return {"result": x * param1 + y * param2}
    return model

# Configure simulation
factory_vars = {"param1": 2, "param2": 3}
invars = {
    "x": {"dist": "uniform", "params": {"loc": 0, "scale": 1}},
    "y": {"dist": "_constant", "params": 5},
}

# Create and run simulation
sim = sim_factory(
    name="my_simulation",
    model_factory=my_model_factory,
    factory_vars=factory_vars,
    invars=invars,
    ndraws=1000,
    seed=42,  # optional, for reproducible results
)

sim.runSim()

# Convert outputs to a dictionary of numpy arrays
results = outvals_to_dict(sim)  # {"Result": array([...])}

# Or get summary statistics per output
print(outvals_summary(sim))
# {"Result": {"mean": ..., "std": ..., "min": ..., "max": ..., "p5": ..., ...}}
```

## API Reference

#### `sim_factory(name, model_factory, factory_vars, invars, ndraws, *, seed=None, verbose=True, debug=False, name_transform=title_case, **sim_kwargs)`

Create a Monte Carlo simulation from a model factory and parameters.

**Parameters:**
- `name` (str): Name of the simulation
- `model_factory` (Callable): Factory function that creates the model
- `factory_vars` (dict): Dictionary of variables to pass to model factory
- `invars` (dict): Dictionary mapping input names to distribution parameters
- `ndraws` (int): Number of Monte Carlo draws to simulate
- `seed` (int, optional): Random seed for reproducible simulations
- `verbose` (bool, optional): Whether to print simulation progress. Defaults to True.
- `debug` (bool, optional): Whether to run in debug mode. Defaults to False.
- `name_transform` (Callable, optional): Applied to each output name before it is added to a case. Defaults to title casing (`"time_savings"` → `"Time_Savings"`); pass `str` to keep output names unchanged.
- `**sim_kwargs`: Additional keyword arguments passed through to `monaco.Sim` (e.g. `firstcaseismedian`, `samplemethod`, `singlethreaded`, `savesimdata`, `savecasedata`, `resultsdir`)

**Returns:**
- `Sim`: Configured Monaco Sim object ready to run simulations (call `sim.runSim()`)

**Example:**
```python
sim = sim_factory(
    name="example_sim",
    model_factory=my_factory,
    factory_vars={"param": 10},
    invars={"x": {"dist": "norm", "params": {"loc": 0, "scale": 1}}},
    ndraws=5000,
    seed=42,
)
sim.runSim()
```

#### `outvals_to_dict(sim)`

Convert simulation output values to a dictionary.

**Parameters:**
- `sim` (Sim): A Monaco Sim object that has been run

**Returns:**
- `dict[str, np.ndarray]`: Dictionary mapping output variable names to numpy arrays of output values

```python
results = outvals_to_dict(sim)
# results = {"Result": array([1.23, 4.56, ...]), "Other_Output": array([...])}
```

#### `outvals_to_dataframe(sim)`

Convert scalar simulation output values to a pandas DataFrame (one column per output variable, one row per case). Requires the `pandas` extra:

```python
df = outvals_to_dataframe(sim)
df["Result"].describe()
```

#### `outvals_summary(sim, percentiles=(5, 25, 50, 75, 95))`

Compute summary statistics for each scalar output variable.

**Returns:**
- `dict[str, dict[str, float]]`: Per-output `mean`, `std`, `min`, `max`, and `p<percentile>` entries

```python
outvals_summary(sim, percentiles=(2.5, 50, 97.5))
# {"Result": {"mean": 3.1, "std": 0.4, "min": ..., "max": ..., "p2.5": ..., "p50": ..., "p97.5": ...}}
```

#### `sim_correlations(sim)`

Correlation matrix between all scalar input and output variables (thin wrapper over `Sim.corr()`).

**Returns:**
- `tuple[np.ndarray, list[str]]`: The correlation matrix and the list of variable names for its rows/columns

#### Lower-level building blocks

`params_to_sim`, `params_to_model`, `case_vals_to_dict`, `output_to_case`, and `title_case` are also exported for composing with an existing `monaco.Sim` — see their docstrings.

## Input Variables Configuration

The `invars` dictionary supports two types of inputs:

### 1. Probabilistic Distributions

For random variables, specify a distribution and its parameters. The distribution may be a [scipy.stats](https://docs.scipy.org/doc/scipy/reference/stats.html) distribution object or its name as a string:

```python
import scipy.stats

invars = {
    "temperature": {
        "dist": "norm",
        "params": {"loc": 20, "scale": 5},
    },
    "pressure": {
        "dist": scipy.stats.uniform,
        "params": {"loc": 10, "scale": 2},
    },
}
```

Optional per-variable keys are passed through to `Sim.addInVar`:

- `nummap` (dict): Map drawn numbers to other values, e.g. `{"dist": "randint", "params": {"low": 0, "high": 2}, "nummap": {0: "slow", 1: "fast"}}`
- `seed` (int): Per-variable random seed

### 2. Constants

For constant values, use the special `_constant` distribution:

```python
invars = {
    "gravity": {
        "dist": "_constant",
        "params": 9.81,
    },
    "config": {
        "dist": "_constant",
        "params": {"setting1": 100, "setting2": 200},
    },
}
```

### Using UI elements (marimo)

Everywhere a value appears — distribution params, constants, and `factory_vars` — you may pass either a plain value or an object with a `.value` attribute, such as a marimo UI element. This makes it easy to drive simulations from notebook sliders:

```python
import marimo as mo

rate = mo.ui.slider(0.01, 0.20, value=0.08)

sim = sim_factory(
    ...,
    factory_vars={"discount_rate": rate},  # .value unwrapped automatically
    invars={
        "annual_benefit": {"dist": "norm", "params": {"loc": mo.ui.number(value=35000), "scale": 10000}},
    },
    ...
)
```

See [`examples/marimo_style.py`](examples/marimo_style.py) for a runnable version.

## Parameter Normalization

The library automatically normalizes parameter names by:
- Converting to lowercase
- Removing special characters
- Collapsing whitespace to underscores

For example: `"Air Temperature"` becomes `"air_temperature"`.

If two names would normalize to the same key (e.g. `"My Var"` and `"my_var"`), a `DuplicateKeyError` is raised instead of silently overwriting one value.

## Output Formatting

By default, output names are converted to title case with underscores preserved (`"time_savings"` → `"Time_Savings"`). Pass `name_transform=str` to `sim_factory` to keep output names unchanged, or supply any other `Callable[[str], str]`.

## Errors

- `InvalidInVarSpecError`: An `invars` entry is not a dict or is missing `dist`/`params`
- `UnknownDistributionError`: A distribution name doesn't resolve to a scipy.stats distribution
- `DuplicateKeyError`: Two names normalize to the same parameter key
- `PandasNotInstalledError`: `outvals_to_dataframe` was called without pandas installed

## Development

```bash
uv sync                                       # install dependencies
uv run pytest                                 # tests with coverage
uv run ruff check monaco_dict_utils tests    # lint
uv run ruff format monaco_dict_utils tests   # format
uv run ty check monaco_dict_utils            # typecheck
```
