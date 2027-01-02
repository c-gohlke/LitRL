"""Show the unit commitment days that `scripts.unit_commitment.run` logged to MLflow."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import plotly.graph_objects as go
from dash import Dash, Input, Output, dcc, html
from dash.exceptions import PreventUpdate

from litrl.env.typing import GymId
from litrl.env.unit_commitment import COST_COLORS, DEMAND_COLOR, GENERATOR_COLORS, HORIZON, IMBALANCE_COST
from scripts.unit_commitment.run import DAY_ARTIFACT, NETWORK_ARTIFACT

Day = dict[str, Any]

MARGIN = {"l": 70, "r": 20, "t": 60, "b": 60}
LEGEND = {"orientation": "h", "x": 0, "y": 1.0, "yanchor": "bottom", "traceorder": "normal"}


def run_options() -> list[dict[str, str]]:
    """List the unit commitment runs of the store, the one started last first."""
    runs = mlflow.search_runs(
        search_all_experiments=True,
        filter_string=f"tags.env = '{GymId.UNIT_COMMITMENT.value}'",
        order_by=["attributes.start_time DESC"],
    )
    return [
        {
            "label": (
                f"{run['start_time'].to_pydatetime().astimezone():%Y-%m-%d %H:%M} · {run['tags.agent']} · "
                f"seed {run['params.seed']} · {run['metrics.cost/Total']:,.0f} $"
            ),
            "value": run["run_id"],
        }
        for _, run in runs.iterrows()
    ]


def load_day(run_id: str) -> Day:
    day: Day = mlflow.artifacts.load_dict(f"runs:/{run_id}/{DAY_ARTIFACT}")
    return day


def load_network_figure(run_id: str, hour: int) -> go.Figure:
    """Read the network in one hour of the day's plan."""
    network = mlflow.artifacts.load_dict(f"runs:/{run_id}/{NETWORK_ARTIFACT}")
    return go.Figure(network["hours"][hour])


def dispatch_figure(day: Day) -> go.Figure:
    """Plot the output of each generator under the demand."""
    outputs = np.array(day["outputs"])
    hours = np.arange(len(outputs))
    figure = go.Figure()
    for generator, name in enumerate(day["generators"]):
        figure.add_bar(x=hours, y=outputs[:, generator], name=name, marker_color=GENERATOR_COLORS[generator])
    figure.add_scatter(
        x=hours,
        y=np.array(day["demand"]).sum(axis=1),
        name="Demand",
        mode="lines",
        line={"color": DEMAND_COLOR, "width": 2, "shape": "hvh"},
    )
    figure.update_layout(
        title="Output of each generator and demand",
        xaxis={"title": "Hour", "dtick": 2},
        yaxis_title="Output (MW)",
        barmode="stack",
        template="plotly_white",
        margin=MARGIN,
        legend={"traceorder": "normal"},
    )
    return figure


def cost_figure(day: Day) -> go.Figure:
    """Plot the cost of each hour by component."""
    costs = np.array(day["costs"])
    hours = np.arange(len(costs))
    figure = go.Figure()
    for component, name in enumerate(day["cost_components"]):
        figure.add_bar(x=hours, y=costs[:, component], name=name, marker_color=COST_COLORS[component])
    figure.update_layout(
        title="Cost of each hour by component",
        xaxis={"title": "Hour", "dtick": 2},
        yaxis_title="Cost ($)",
        barmode="stack",
        template="plotly_white",
        margin=MARGIN,
        legend=LEGEND,
    )
    return figure


def totals(day: Day) -> dict[str, str]:
    """Sum the day: its cost, in total and by component, the energy that was demanded and the imbalance."""
    costs = np.array(day["costs"])
    # MWh per hour: the env charges each MWh that a bus has above or below its demand at the cost of imbalance.
    imbalance = costs[:, day["cost_components"].index("Imbalance")] / IMBALANCE_COST
    return {
        "Total cost": f"{costs.sum():,.0f} $",
        **{name: f"{costs[:, component].sum():,.0f} $" for component, name in enumerate(day["cost_components"])},
        "Energy demanded": f"{np.sum(day['demand']):,.0f} MWh",
        "Energy imbalance": f"{imbalance.sum():,.0f} MWh",
    }


def layout() -> html.Div:
    options = run_options()
    return html.Div(
        style={"fontFamily": "sans-serif", "maxWidth": "1100px", "margin": "0 auto", "padding": "16px"},
        children=[
            html.H1("Unit commitment day"),
            dcc.Dropdown(
                id="run",
                options=options,
                value=options[0]["value"] if len(options) > 0 else None,
                placeholder=f"No unit commitment run in {mlflow.get_tracking_uri()}",
                clearable=False,
            ),
            html.Div(id="totals", style={"display": "flex", "gap": "12px", "flexWrap": "wrap", "margin": "16px 0"}),
            dcc.Graph(id="dispatch"),
            dcc.Graph(id="cost"),
            html.H2("Network in one hour of the MILP's plan for the day"),
            html.Label("Hour", htmlFor="hour"),
            dcc.Slider(id="hour", min=0, max=HORIZON - 1, step=1, value=0, marks={h: str(h) for h in range(HORIZON)}),
            dcc.Graph(id="network"),
        ],
    )


def make_app(save_dir: Path) -> Dash:
    """Build the dashboard of the unit commitment runs in the MLflow store at `save_dir`."""
    mlflow.set_tracking_uri(str(save_dir))
    app = Dash(__name__, title="Unit commitment")
    # A function: the runs are listed again each time the page is loaded.
    app.layout = layout

    @app.callback(
        Output("totals", "children"),
        Output("dispatch", "figure"),
        Output("cost", "figure"),
        Input("run", "value"),
    )
    def show_run(run_id: str | None) -> tuple[list[html.Div], go.Figure, go.Figure]:
        if run_id is None:
            raise PreventUpdate
        day = load_day(run_id)
        tiles = [
            html.Div(
                style={"border": "1px solid #ddd", "borderRadius": "8px", "padding": "8px 16px"},
                children=[
                    html.Div(name, style={"color": "#666", "fontSize": "13px"}),
                    html.Div(value, style={"fontSize": "22px"}),
                ],
            )
            for name, value in totals(day).items()
        ]
        return tiles, dispatch_figure(day), cost_figure(day)

    @app.callback(Output("network", "figure"), Input("run", "value"), Input("hour", "value"))
    def show_network(run_id: str | None, hour: int) -> go.Figure:
        if run_id is None:
            raise PreventUpdate
        return load_network_figure(run_id, hour)

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--save-dir", required=True, type=Path, help="the MLflow store of the runs, e.g. ~/mlflow")
    parser.add_argument("--port", required=True, type=int, help="the port of the dashboard, e.g. 8050")
    args = parser.parse_args()

    make_app(args.save_dir.expanduser()).run(port=args.port)
