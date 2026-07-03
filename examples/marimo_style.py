"""Example using .value-carrying objects, as produced by marimo UI elements.

In a marimo notebook you would build sliders/number inputs and pass them
directly into factory_vars and invars — monaco-dict-utils unwraps their
``.value`` attribute automatically. This script simulates that pattern with a
minimal stand-in class so it can run outside a notebook.

Run with: uv run python examples/marimo_style.py

For a full marimo notebook example, see:
https://github.com/hbmartin/ai-roi-mcm-npv-marimo
"""

from monaco_dict_utils import outvals_summary, sim_factory


class Slider:
    """Stand-in for a marimo UI element (e.g. mo.ui.slider) with a .value."""

    def __init__(self, value: float) -> None:
        """Store the current slider value."""
        self.value = value


def npv_model_factory(discount_rate: float, initial_cost: float) -> callable:
    """Build a two-year NPV model with fixed discount rate and initial cost."""

    def model(annual_benefit: float) -> dict[str, float]:
        npv = -initial_cost + sum(
            annual_benefit / (1 + discount_rate) ** year for year in (1, 2)
        )
        return {"npv": npv}

    return model


def main() -> None:
    """Configure, run, and summarize the simulation from UI-style inputs."""
    # In marimo these would be mo.ui.slider(...) elements
    discount_rate = Slider(0.08)
    initial_cost = Slider(50_000)
    benefit_mean = Slider(35_000)
    benefit_spread = Slider(10_000)

    sim = sim_factory(
        name="npv_simulation",
        # UI elements can be passed directly; .value is unwrapped automatically
        factory_vars={"discount_rate": discount_rate, "initial_cost": initial_cost},
        model_factory=npv_model_factory,
        invars={
            "annual_benefit": {
                "dist": "norm",
                "params": {"loc": benefit_mean, "scale": benefit_spread},
            },
        },
        ndraws=2000,
        seed=7,
        verbose=False,
    )
    sim.runSim()

    stats = outvals_summary(sim)["Npv"]
    print(
        f"NPV: mean={stats['mean']:,.0f} p5={stats['p5']:,.0f} p95={stats['p95']:,.0f}",
    )


if __name__ == "__main__":
    main()
