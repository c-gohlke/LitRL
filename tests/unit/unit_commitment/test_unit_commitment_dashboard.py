from pathlib import Path

import pytest

from litrl.env.unit_commitment import COST_COMPONENTS, HORIZON, IMBALANCE_COST
from scripts.unit_commitment.dashboard import (
    cost_figure,
    dispatch_figure,
    load_day,
    load_network_figure,
    run_options,
    totals,
)
from scripts.unit_commitment.run import log_day, play_day


def test_logged_day_is_read_back_and_drawn(tmp_path: Path) -> None:
    env, network = play_day(seed=7)

    run_id = log_day(env, network, seed=7, save_dir=tmp_path)

    assert [option["value"] for option in run_options()] == [run_id]
    day = load_day(run_id)
    assert day["outputs"] == env.outputs.tolist()
    assert day["costs"] == env.costs.tolist()
    assert day["demand"] == env.demand[:HORIZON].tolist()
    assert totals(day)["Total cost"] == f"{env.costs.sum():,.0f} $"
    dispatch = dispatch_figure(day)
    assert [trace.name for trace in dispatch.data] == [*env.generators, "Demand"]
    assert list(dispatch.data[0].y) == pytest.approx(env.outputs[:, 0])
    cost = cost_figure(day)
    assert [trace.name for trace in cost.data] == list(COST_COMPONENTS)
    assert sum(sum(trace.y) for trace in cost.data) == pytest.approx(env.costs.sum())
    # The network of the plan shows what was played: hour 12, the first bus.
    annotations = load_network_figure(run_id, hour=12).layout.annotations
    bus_labels = [annotation.text for annotation in annotations if annotation.text.startswith("<b>Bus")]
    assert bus_labels[0] == (
        f"<b>Bus 0</b><br>produces {env.outputs[12, 0]:.0f} MW<br>demands {env.demand[12, 0]:.0f} MW"
    )
    assert len(bus_labels) == env.n_buses


def test_energy_imbalance_is_what_the_day_was_charged() -> None:
    # Bus 0 produces what bus 1 demands, and the day was charged 2 MWh of imbalance.
    day = {
        "cost_components": list(COST_COMPONENTS),
        "demand": [[0.0, 10.0, 0.0]],
        "outputs": [[8.0, 0.0, 0.0]],
        "costs": [[160.0, 0.0, 2 * IMBALANCE_COST]],
    }

    assert totals(day)["Energy imbalance"] == "2 MWh"
    assert totals(day)["Energy demanded"] == "10 MWh"
