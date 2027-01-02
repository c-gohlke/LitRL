from __future__ import annotations

import io
import sys
from typing import TYPE_CHECKING, Any

import gymnasium as gym
import numpy as np
import numpy.typing as npt
import pyarrow.parquet as pq
from gymnasium.spaces import Box
from PIL import Image
from plotly.subplots import make_subplots

from litrl.common.config import CONFIG_DIR, get_unit_commitment_config

if TYPE_CHECKING:
    from pathlib import Path

    import plotly.graph_objects as go
    from typing_extensions import Self

    from litrl.schema.unit_commitment import UnitCommitmentEnvSchema

HORIZON = 24  # hours
IMBALANCE_COST = 1000.0  # $/MWh that a bus has above or below its demand
REWARD_SCALE = 10_000.0  # $ per unit of reward
FLOW_TOLERANCE = 1e-3  # MW a bus may send beyond what it has: an action holds 32-bit numbers

COST_COMPONENTS = ("Fuel", "Start-up", "Imbalance")
GENERATOR_COLORS = (
    "#257de0",
    "#f47230",
    "#00b894",
    "#8e5bd0",
    "#d64545",
    "#7a5c3e",
    "#e05aa8",
    "#7f8790",
    "#b5b81e",
    "#17a7c2",
)
COST_COLORS = ("#f2a600", "#ee7fac", "#008a17")
DEMAND_COLOR = "#191919"
FRAME_WIDTH = 800
FRAME_HEIGHT = 600


def read_scenarios(path: Path, n_buses: int) -> npt.NDArray[np.float64]:
    """Read the demand of each scenario in MW, (scenarios, hours, buses), from a parquet file with one row per entry."""
    table = pq.read_table(path).sort_by([("scenario", "ascending"), ("hour", "ascending"), ("bus", "ascending")])
    demand: npt.NDArray[np.float64] = table["demand"].to_numpy().reshape(-1, HORIZON + 1, n_buses)
    return demand


class UnitCommitment(gym.Env[npt.NDArray[np.float32], npt.NDArray[np.float32]]):
    """Decide each hour of a day how much each generator produces, to serve the demand at the lowest cost.

    The buses, the generators and the lines are those of `config`. A day is one of `scenarios`, the demand in MW per
    scenario, hour and bus. A scenario has one more hour than the horizon: the last observation shows the demand
    after the day.

    The action is the output of each generator in MW, then the flow of each line in MW. An output of zero stops the
    generator, an output within its range runs it, and a generator switches on or off only after its minimum up or
    down time. Each generator sits at its own bus. A flow is positive from the sender of its line to the receiver
    and negative the other way; it stays within the capacity of the line, and a bus sends no more than it produces
    and receives. The reward is minus the hour's cost: fuel, start-ups and the imbalance
    of each bus, which is what the bus has above or below its demand.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 2}  # noqa: RUF012

    def __init__(
        self,
        config: UnitCommitmentEnvSchema,
        scenarios: npt.NDArray[np.float64],
        render_mode: str | None = None,
    ) -> None:
        self.render_mode = render_mode
        self.scenarios = scenarios
        self.n_buses = config.n_buses
        generators, lines = config.generators, config.lines
        # One entry per generator.
        self.generators = [generator.name for generator in generators]
        self.min_output = np.array([generator.min_output for generator in generators])  # MW
        self.max_output = np.array([generator.max_output for generator in generators])  # MW
        self.marginal_cost = np.array([generator.marginal_cost for generator in generators])  # $/MWh
        self.no_load_cost = np.array([generator.no_load_cost for generator in generators])  # $ per hour on
        self.startup_cost = np.array([generator.startup_cost for generator in generators])  # $
        self.min_up = np.array([generator.min_up for generator in generators])  # hours
        self.min_down = np.array([generator.min_down for generator in generators])  # hours
        # One entry per line: the bus a positive flow leaves and the bus it reaches.
        self.senders = np.array([line.sender for line in lines], dtype=np.intp)
        self.receivers = np.array([line.receiver for line in lines], dtype=np.intp)
        self.line_capacity = np.array([line.capacity for line in lines])  # MW, one entry per line
        # One row per line: +1 at the bus a positive flow leaves, -1 at the bus it reaches.
        self.incidence = np.zeros((len(lines), self.n_buses))
        self.incidence[np.arange(len(lines)), self.senders] = 1
        self.incidence[np.arange(len(lines)), self.receivers] = -1
        self.action_space = Box(
            low=np.concatenate([np.zeros(self.n_buses), -self.line_capacity]).astype(np.float32),
            high=np.concatenate([self.max_output, self.line_capacity]).astype(np.float32),
            dtype=np.float32,
        )
        self.observation_space = Box(low=-1, high=1, shape=(self.n_buses + 2,), dtype=np.float32)

    @classmethod
    def from_config(cls: type[Self], render_mode: str | None = None) -> Self:
        """Build the env of `litrl/config/env/unit_commitment.yaml`."""
        config = get_unit_commitment_config()
        scenarios = read_scenarios(CONFIG_DIR.joinpath("env", config.scenarios), config.n_buses)
        return cls(config, scenarios, render_mode)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[npt.NDArray[np.float32], dict[str, Any]]:
        super().reset(seed=seed, options=options)
        self.hour = 0
        # Hours since the generator last switched: positive while on, negative while off.
        self.hours_since_switch = -self.min_down
        self.demand = self.scenarios[self.np_random.integers(len(self.scenarios))].copy()  # (hours, buses), MW
        self.outputs = np.zeros((HORIZON, self.n_buses))
        self.costs = np.zeros((HORIZON, len(COST_COMPONENTS)))
        return self._observation(), {}

    def step(
        self,
        action: npt.NDArray[np.float32],
    ) -> tuple[npt.NDArray[np.float32], float, bool, bool, dict[str, Any]]:
        output = action[: self.n_buses].astype(np.float64)
        flow = action[self.n_buses :].astype(np.float64)
        commitment = output > 0
        if ((output != 0) & ((output < self.min_output) | (output > self.max_output))).any():
            msg = f"Outputs {output} leave the output range of a running generator"
            raise ValueError(msg)
        running = self.hours_since_switch > 0
        may_switch = np.abs(self.hours_since_switch) >= np.where(running, self.min_up, self.min_down)
        if ((commitment != running) & ~may_switch).any():
            msg = f"Outputs {output} break a minimum up or down time"
            raise ValueError(msg)
        # Compared as 32-bit numbers, as the action holds them: a capacity may have no exact 32-bit value.
        if (np.abs(action[self.n_buses :]) > self.line_capacity.astype(np.float32)).any():
            msg = f"Flows {flow} exceed the capacity of a line"
            raise ValueError(msg)
        # MW each bus has for its demand: what it produces and what the lines bring, less what they take away.
        available = output - flow @ self.incidence
        if (available < -FLOW_TOLERANCE).any():
            msg = f"Flows {flow} take more from a bus than it produces and receives"
            raise ValueError(msg)
        imbalance = available - self.demand[self.hour]
        self.costs[self.hour] = (
            (commitment * (self.no_load_cost + self.marginal_cost * output)).sum(),
            self.startup_cost[commitment & ~running].sum(),
            IMBALANCE_COST * np.abs(imbalance).sum(),
        )
        cost = self.costs[self.hour].sum()
        self.hours_since_switch = np.where(
            commitment == running,
            self.hours_since_switch + np.sign(self.hours_since_switch),
            np.where(commitment, 1, -1),
        )
        self.outputs[self.hour] = output
        self.hour += 1
        return self._observation(), -float(cost) / REWARD_SCALE, self.hour == HORIZON, False, {"cost": float(cost)}

    def _observation(self) -> npt.NDArray[np.float32]:
        """Describe the generators, the demand and the hour.

        Per generator, how far it is into its minimum up (positive) or down (negative) time, then the demand of all
        buses together and the hour.
        """
        minimum_hours = np.where(self.hours_since_switch > 0, self.min_up, self.min_down)
        state = np.clip(self.hours_since_switch / minimum_hours, -1, 1)
        demand = self.demand[self.hour].sum() / self.max_output.sum()
        return np.array([*state, demand, self.hour / HORIZON], dtype=np.float32)

    def figure(self) -> go.Figure:
        """Plot the played hours: the output of each generator under the demand, and the cost by component."""
        figure = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08)
        hours = np.arange(HORIZON)
        played = hours[: self.hour]

        for generator, name in enumerate(self.generators):
            figure.add_bar(
                x=played,
                y=self.outputs[: self.hour, generator],
                name=name,
                marker_color=GENERATOR_COLORS[generator],
                legend="legend",
                row=1,
                col=1,
            )
        figure.add_scatter(
            x=hours,
            y=self.demand[:HORIZON].sum(axis=1),
            name="Demand",
            mode="lines",
            line={"color": DEMAND_COLOR, "width": 2, "shape": "hvh"},
            legend="legend",
            row=1,
            col=1,
        )
        for component, name in enumerate(COST_COMPONENTS):
            figure.add_scatter(
                x=played,
                y=self.costs[: self.hour, component],
                name=name,
                mode="lines+markers",
                line={"color": COST_COLORS[component], "width": 2},
                legend="legend2",
                row=2,
                col=1,
            )

        figure.update_yaxes(title_text="Output (MW)", range=[0, 1.05 * self.max_output.sum()], row=1, col=1)
        figure.update_yaxes(title_text="Cost ($)", rangemode="tozero", row=2, col=1)
        figure.update_xaxes(range=[-0.5, HORIZON - 0.5], dtick=2)
        figure.update_xaxes(title_text="Hour", row=2, col=1)
        figure.update_layout(
            barmode="stack",
            template="plotly_white",
            width=FRAME_WIDTH,
            height=FRAME_HEIGHT,
            margin={"l": 70, "r": 20, "t": 40, "b": 60},
            legend={"orientation": "h", "x": 0, "y": 1.0, "yanchor": "bottom"},
            legend2={"orientation": "h", "x": 0, "y": 0.46, "yanchor": "bottom"},
        )
        return figure

    def render(self) -> npt.NDArray[np.uint8]:
        """Draw `figure` as an image."""
        # kaleido reads the command line of the running program when it is imported.
        import kaleido

        # One browser stays open between frames: starting one for each frame takes over a second.
        kaleido.start_sync_server(silence_warnings=True)
        png = kaleido.calc_fig_sync(self.figure(), opts={"format": "png"})
        return np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))

    def close(self) -> None:
        """Stop the browser that `render` started."""
        # Only a program that rendered has imported kaleido; the browser is shared by every env of the program.
        kaleido = sys.modules.get("kaleido")
        if kaleido is not None:
            kaleido.stop_sync_server(silence_warnings=True)
