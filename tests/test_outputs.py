"""Tests for the outputs module."""

from unittest.mock import Mock, patch

import numpy as np
import pytest

from monaco_dict_utils.outputs import (
    PandasNotInstalledError,
    _import_pandas,
    outvals_summary,
    outvals_to_dataframe,
    outvals_to_dict,
    sim_correlations,
)


def _mock_sim_with_outvars(outvars: dict) -> Mock:
    mock_sim = Mock()
    mocked = {}
    for name, nums in outvars.items():
        outvar = Mock()
        outvar.nums = nums
        mocked[name] = outvar
    mock_sim.outvars = mocked
    mock_sim.scalarOutVars.return_value = mocked
    return mock_sim


class TestOutvalsToDict:
    def test_outvals_to_dict(self):
        mock_sim = _mock_sim_with_outvars({"var1": [1, 2, 3], "var2": [4, 5, 6]})

        result = outvals_to_dict(mock_sim)

        assert set(result) == {"var1", "var2"}
        np.testing.assert_array_equal(result["var1"], [1, 2, 3])
        np.testing.assert_array_equal(result["var2"], [4, 5, 6])

    def test_empty_outvars(self):
        mock_sim = _mock_sim_with_outvars({})

        assert outvals_to_dict(mock_sim) == {}

    def test_returns_numpy_arrays(self):
        mock_sim = _mock_sim_with_outvars({"single_var": [10, 20, 30]})

        result = outvals_to_dict(mock_sim)

        assert isinstance(result["single_var"], np.ndarray)


class TestOutvalsToDataframe:
    def test_outvals_to_dataframe(self):
        mock_sim = _mock_sim_with_outvars({"var1": [1, 2, 3], "var2": [4, 5, 6]})

        df = outvals_to_dataframe(mock_sim)

        assert list(df.columns) == ["var1", "var2"]
        assert len(df) == 3
        assert df["var2"].tolist() == [4, 5, 6]

    def test_raises_without_pandas(self):
        mock_sim = _mock_sim_with_outvars({"var1": [1, 2, 3]})

        with (
            patch.dict("sys.modules", {"pandas": None}),
            pytest.raises(PandasNotInstalledError, match="pandas is required"),
        ):
            outvals_to_dataframe(mock_sim)


class TestOutvalsSummary:
    def test_summary_statistics(self):
        nums = list(range(101))
        mock_sim = _mock_sim_with_outvars({"var1": nums})

        summary = outvals_summary(mock_sim)

        stats = summary["var1"]
        assert stats["mean"] == 50.0
        assert stats["min"] == 0.0
        assert stats["max"] == 100.0
        assert stats["p50"] == 50.0
        assert stats["p5"] == 5.0
        assert stats["p95"] == 95.0

    def test_custom_percentiles(self):
        mock_sim = _mock_sim_with_outvars({"var1": list(range(101))})

        summary = outvals_summary(mock_sim, percentiles=(2.5, 97.5))

        assert set(summary["var1"]) == {"mean", "std", "min", "max", "p2.5", "p97.5"}

    def test_empty_sim(self):
        mock_sim = _mock_sim_with_outvars({})

        assert outvals_summary(mock_sim) == {}


class TestSimCorrelations:
    def test_wraps_sim_corr(self):
        mock_sim = Mock()
        matrix = np.eye(2)
        mock_sim.corr.return_value = (matrix, ["a", "b"])

        corr, names = sim_correlations(mock_sim)

        np.testing.assert_array_equal(corr, matrix)
        assert names == ["a", "b"]
        mock_sim.corr.assert_called_once_with()
