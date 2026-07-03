"""End-to-end tests that run real Monaco simulations."""

import numpy as np
import pytest
import scipy.stats

from monaco_dict_utils import (
    outvals_summary,
    outvals_to_dataframe,
    outvals_to_dict,
    sim_correlations,
    sim_factory,
)

NDRAWS = 32


def linear_model_factory(slope, intercept):
    def model(x, offset):
        return {"y_out": slope * x + intercept + offset}

    return model


class FakeUIElement:
    """Stand-in for a marimo UI element carrying a .value attribute."""

    def __init__(self, value):
        self.value = value


def _make_sim(seed=12345, **kwargs):
    return sim_factory(
        name="integration_test",
        model_factory=linear_model_factory,
        factory_vars={"slope": 2.0, "intercept": 1.0},
        invars={
            "x": {"dist": "uniform", "params": {"loc": 0, "scale": 1}},
            "offset": {"dist": "_constant", "params": 0.5},
        },
        ndraws=NDRAWS,
        seed=seed,
        verbose=False,
        **kwargs,
    )


class TestEndToEnd:
    def test_run_and_extract_outputs(self):
        sim = _make_sim()
        sim.runSim()

        results = outvals_to_dict(sim)

        assert list(results) == ["Y_Out"]
        y = results["Y_Out"]
        assert isinstance(y, np.ndarray)
        assert len(y) == NDRAWS
        # y = 2*x + 1 + 0.5 with x in [0, 1)
        assert np.all(y >= 1.5)
        assert np.all(y <= 3.5)

    def test_seed_reproducibility(self):
        sim_a = _make_sim(seed=42)
        sim_a.runSim()
        sim_b = _make_sim(seed=42)
        sim_b.runSim()
        sim_c = _make_sim(seed=43)
        sim_c.runSim()

        y_a = outvals_to_dict(sim_a)["Y_Out"]
        y_b = outvals_to_dict(sim_b)["Y_Out"]
        y_c = outvals_to_dict(sim_c)["Y_Out"]

        np.testing.assert_array_equal(y_a, y_b)
        assert not np.array_equal(y_a, y_c)

    def test_string_dist_matches_scipy_object(self):
        sim_str = _make_sim(seed=7)
        sim_str.runSim()

        sim_obj = sim_factory(
            name="integration_test",
            model_factory=linear_model_factory,
            factory_vars={"slope": 2.0, "intercept": 1.0},
            invars={
                "x": {"dist": scipy.stats.uniform, "params": {"loc": 0, "scale": 1}},
                "offset": {"dist": "_constant", "params": 0.5},
            },
            ndraws=NDRAWS,
            seed=7,
            verbose=False,
        )
        sim_obj.runSim()

        np.testing.assert_array_equal(
            outvals_to_dict(sim_str)["Y_Out"],
            outvals_to_dict(sim_obj)["Y_Out"],
        )

    def test_identity_name_transform(self):
        sim = _make_sim(name_transform=str)
        sim.runSim()

        assert list(outvals_to_dict(sim)) == ["y_out"]

    def test_sim_kwargs_passthrough(self):
        sim = _make_sim(firstcaseismedian=True)

        assert sim.firstcaseismedian is True

    def test_value_objects_in_specs(self):
        sim = sim_factory(
            name="integration_test",
            model_factory=linear_model_factory,
            factory_vars={"slope": FakeUIElement(2.0), "intercept": 1.0},
            invars={
                "x": {
                    "dist": "uniform",
                    "params": {"loc": FakeUIElement(0), "scale": FakeUIElement(1)},
                },
                "offset": {"dist": "_constant", "params": FakeUIElement(0.5)},
            },
            ndraws=NDRAWS,
            seed=12345,
            verbose=False,
        )
        sim.runSim()
        reference_sim = _make_sim()
        reference_sim.runSim()

        np.testing.assert_array_equal(
            outvals_to_dict(sim)["Y_Out"],
            outvals_to_dict(reference_sim)["Y_Out"],
        )

    def test_nummap_inputs(self):
        def scenario_factory(multiplier):
            def model(scenario_value):
                return {"scaled": scenario_value * multiplier}

            return model

        sim = sim_factory(
            name="nummap_test",
            model_factory=scenario_factory,
            factory_vars={"multiplier": 1.0},
            invars={
                "scenario_value": {
                    "dist": "randint",
                    "params": {"low": 0, "high": 2},
                    "nummap": {0: 10.0, 1: 20.0},
                },
            },
            ndraws=NDRAWS,
            seed=99,
            verbose=False,
        )
        sim.runSim()

        scaled = outvals_to_dict(sim)["Scaled"]
        assert set(np.unique(scaled)) <= {10.0, 20.0}

    def test_outvals_summary(self):
        sim = _make_sim()
        sim.runSim()

        summary = outvals_summary(sim)

        stats = summary["Y_Out"]
        assert 1.5 <= stats["p5"] <= stats["p50"] <= stats["p95"] <= 3.5
        assert stats["min"] <= stats["mean"] <= stats["max"]

    def test_outvals_to_dataframe(self):
        sim = _make_sim()
        sim.runSim()

        df = outvals_to_dataframe(sim)

        assert list(df.columns) == ["Y_Out"]
        assert len(df) == NDRAWS

    def test_sim_correlations(self):
        sim = _make_sim()
        sim.runSim()

        corr, names = sim_correlations(sim)

        assert "x" in names
        assert "Y_Out" in names
        # y is a linear function of x, so they should be perfectly correlated
        i, j = names.index("x"), names.index("Y_Out")
        assert corr[i][j] == pytest.approx(1.0)
