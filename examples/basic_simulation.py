"""Basic monaco-dict-utils example: a linear model with one random input.

Run with: uv run python examples/basic_simulation.py
"""

from monaco_dict_utils import outvals_summary, outvals_to_dict, sim_factory


def revenue_model_factory(price: float, cost_per_unit: float) -> callable:
    """Build a revenue model with fixed price and unit cost."""

    def model(units_sold: float, discount: float) -> dict[str, float]:
        revenue = units_sold * price * (1 - discount)
        profit = revenue - units_sold * cost_per_unit
        return {"revenue": revenue, "profit": profit}

    return model


def main() -> None:
    """Configure, run, and summarize the simulation."""
    sim = sim_factory(
        name="revenue_simulation",
        model_factory=revenue_model_factory,
        factory_vars={"price": 12.0, "cost_per_unit": 7.5},
        invars={
            # Any scipy.stats distribution name works here
            "units_sold": {"dist": "norm", "params": {"loc": 1000, "scale": 150}},
            "discount": {"dist": "uniform", "params": {"loc": 0.0, "scale": 0.2}},
        },
        ndraws=1000,
        seed=42,  # reproducible results
        verbose=False,
    )
    sim.runSim()

    results = outvals_to_dict(sim)
    print(f"Output variables: {list(results)}")

    for name, stats in outvals_summary(sim).items():
        print(
            f"{name}: mean={stats['mean']:.1f} "
            f"p5={stats['p5']:.1f} p50={stats['p50']:.1f} p95={stats['p95']:.1f}",
        )


if __name__ == "__main__":
    main()
