# Unit commitment

`UnitCommitment-v0` is the unit commitment problem of a power system as a Gymnasium environment: each hour of a day,
decide how much each generator produces, to serve the demand at the lowest cost. The cost counts fuel, start-ups and
imbalance, and a generator keeps to its output range and to its minimum up and down times.

Each generator sits at its own bus, and `env.demand` is the demand per hour and bus in MW. `reset` picks the day
among the scenarios of the parquet file that `litrl/config/env/unit_commitment.yaml` names.
`scripts/unit_commitment/scenarios.py` writes that file: it draws days and keeps those that the generators can
serve without imbalance. The same config sets the number of buses (`n_buses`, ten as shipped), the generator of
each bus, and the lines between the buses with their capacities.

An action gives the output of each generator and then the flow of each line, positive from the sender of the line
to its receiver. The env rejects a flow beyond the capacity of its line and a bus that sends more than it produces
and receives. The imbalance of a bus is what it has above or below its demand, and each MWh of it is charged, in
either direction.

`MILPAgent` is the reference to compare a learned policy with. It solves the rest of the day as a mixed-integer
linear program with cvxpy and plays its first hour:

```python
from litrl.algo.unit_commitment.agent import MILPAgent
from litrl.env.unit_commitment import UnitCommitment

env = UnitCommitment.from_config()
env.reset(seed=0)
agent = MILPAgent()
cost, done = 0.0, False
while not done:
    _, _, done, _, info = env.step(agent.get_action(env))
    cost += info["cost"]
print(f"Cost of the day: ${cost:,.0f}")
```
