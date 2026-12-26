from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
import numpy.typing as npt
from gymnasium.spaces import Box, Discrete

# One entry per generator: baseload, mid-merit, peaker.
MIN_OUTPUT = np.array([150.0, 80.0, 20.0])  # MW, produced whenever the generator is on
MAX_OUTPUT = np.array([300.0, 200.0, 100.0])  # MW
MARGINAL_COST = np.array([20.0, 35.0, 80.0])  # $/MWh
NO_LOAD_COST = np.array([500.0, 300.0, 100.0])  # $ per hour on
STARTUP_COST = np.array([5000.0, 1500.0, 200.0])  # $
MIN_UP = np.array([6, 3, 1])  # hours a generator stays on once started
MIN_DOWN = np.array([4, 2, 1])  # hours a generator stays off once stopped
N_GENERATORS = len(MIN_OUTPUT)
MERIT_ORDER = np.argsort(MARGINAL_COST)

HORIZON = 24  # hours
LOST_LOAD_COST = 1000.0  # $/MWh of demand that is not served
REWARD_SCALE = 10_000.0  # $ per unit of reward
DEMAND_NOISE = 10.0  # MW, standard deviation of the hourly noise

# COMMITMENTS[action, generator] tells whether the action runs the generator: the action's bits.
COMMITMENTS = (np.arange(2**N_GENERATORS)[:, None] >> np.arange(N_GENERATORS)) & 1 == 1

FRAME_HEIGHT = 200
HOUR_WIDTH = 20
GENERATOR_COLORS = np.array([[60, 90, 160], [240, 160, 40], [200, 50, 50]], dtype=np.uint8)


def dispatch(commitment: npt.NDArray[np.bool_], demand: float) -> npt.NDArray[np.float64]:
    """Share the demand between the running generators, cheapest first, above their minimum output."""
    output = np.where(commitment, MIN_OUTPUT, 0.0)
    for generator in MERIT_ORDER[commitment[MERIT_ORDER]]:
        missing = max(demand - output.sum(), 0.0)
        output[generator] += min(missing, MAX_OUTPUT[generator] - MIN_OUTPUT[generator])
    return output


class UnitCommitment(gym.Env[npt.NDArray[np.float32], np.int64]):
    """Decide each hour of a day which of three generators run, to serve the demand at the lowest cost.

    The action is the set of running generators, one bit per generator. `info["action_mask"]` marks the sets that
    respect the minimum up and down times. The running generators are dispatched in merit order, and the reward is
    minus the hour's cost: fuel, start-ups and lost load.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 4}  # noqa: RUF012

    def __init__(self, render_mode: str | None = None) -> None:
        self.render_mode = render_mode
        self.action_space = Discrete(2**N_GENERATORS)
        self.observation_space = Box(low=-1, high=1, shape=(N_GENERATORS + 2,), dtype=np.float32)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[npt.NDArray[np.float32], dict[str, Any]]:
        super().reset(seed=seed, options=options)
        self.hour = 0
        # Hours since the generator last switched: positive while on, negative while off.
        self.hours_in_state = np.array([MIN_UP[0], -MIN_DOWN[1], -MIN_DOWN[2]])
        # One more hour than the horizon: the last observation shows the demand after the day.
        hours = np.arange(HORIZON + 1)
        daily_shape = 350 - 130 * np.cos(2 * np.pi * (hours - 4) / 24)
        noise = self.np_random.normal(0, DEMAND_NOISE, size=HORIZON + 1)
        self.demand = daily_shape * self.np_random.uniform(0.9, 1.15) + noise
        self.outputs = np.zeros((HORIZON, N_GENERATORS))
        return self._observation(), {"action_mask": self._action_mask()}

    def step(
        self,
        action: np.int64,
    ) -> tuple[npt.NDArray[np.float32], float, bool, bool, dict[str, Any]]:
        if not self._action_mask()[action]:
            msg = f"Commitment {action} breaks a minimum up or down time"
            raise ValueError(msg)
        commitment = COMMITMENTS[action]
        running = self.hours_in_state > 0
        demand = self.demand[self.hour]
        output = dispatch(commitment, demand)
        cost = (
            (commitment * (NO_LOAD_COST + MARGINAL_COST * output)).sum()
            + STARTUP_COST[commitment & ~running].sum()
            + LOST_LOAD_COST * max(demand - output.sum(), 0.0)
        )
        self.hours_in_state = np.where(
            commitment == running,
            self.hours_in_state + np.sign(self.hours_in_state),
            np.where(commitment, 1, -1),
        )
        self.outputs[self.hour] = output
        self.hour += 1
        info = {"action_mask": self._action_mask(), "cost": float(cost)}
        return self._observation(), -float(cost) / REWARD_SCALE, self.hour == HORIZON, False, info

    def _observation(self) -> npt.NDArray[np.float32]:
        """Per generator, how far it is into its minimum up (positive) or down (negative) time, then demand and hour."""
        minimum_hours = np.where(self.hours_in_state > 0, MIN_UP, MIN_DOWN)
        state = np.clip(self.hours_in_state / minimum_hours, -1, 1)
        demand = self.demand[self.hour] / MAX_OUTPUT.sum()
        return np.array([*state, demand, self.hour / HORIZON], dtype=np.float32)

    def _action_mask(self) -> npt.NDArray[np.int8]:
        running = self.hours_in_state > 0
        may_switch = np.abs(self.hours_in_state) >= np.where(running, MIN_UP, MIN_DOWN)
        legal: npt.NDArray[np.bool_] = ((running == COMMITMENTS) | may_switch).all(axis=1)
        return legal.astype(np.int8)

    def render(self) -> npt.NDArray[np.uint8]:
        """Draw the output of each generator as stacked bars, one per hour, under the demand in black."""
        frame = np.full((FRAME_HEIGHT, HORIZON * HOUR_WIDTH, 3), 255, dtype=np.uint8)
        pixels_per_mw = (FRAME_HEIGHT - 1) / MAX_OUTPUT.sum()

        def row(megawatts: float) -> int:
            return FRAME_HEIGHT - 1 - int(megawatts * pixels_per_mw)

        for hour in range(HORIZON):
            columns = slice(hour * HOUR_WIDTH + 2, (hour + 1) * HOUR_WIDTH - 2)
            stacked = np.concatenate([[0.0], np.cumsum(self.outputs[hour])])
            for generator in range(N_GENERATORS):
                frame[row(stacked[generator + 1]) : row(stacked[generator]), columns] = GENERATOR_COLORS[generator]
            demand_row = row(min(self.demand[hour], MAX_OUTPUT.sum()))
            frame[demand_row : demand_row + 2, hour * HOUR_WIDTH : (hour + 1) * HOUR_WIDTH] = 0
        return frame
