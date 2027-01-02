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
from plotly.subplots import make_subplots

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


def bus_figure(day: Day) -> go.Figure:
    """Plot, for each bus, the output of its generator under the demand of the bus."""
    outputs, demand = np.array(day["outputs"]), np.array(day["demand"])
    hours = np.arange(len(outputs))
    titles = [f"Bus {bus}<br>{name}" for bus, name in enumerate(day["generators"])]
    figure = make_subplots(rows=1, cols=len(titles), shared_yaxes=True, subplot_titles=titles)
    figure.update_annotations(font_size=11)
    for bus, name in enumerate(day["generators"]):
        figure.add_bar(x=hours, y=outputs[:, bus], name=name, marker_color=GENERATOR_COLORS[bus], row=1, col=bus + 1)
        figure.add_scatter(
            x=hours,
            y=demand[:, bus],
            name="Demand of the bus",
            mode="lines",
            line={"color": DEMAND_COLOR, "width": 2, "shape": "hvh"},
            legendgroup="demand",
            legendrank=1001,  # after the generators, which have the default rank of 1000
            showlegend=bus == 0,
            row=1,
            col=bus + 1,
        )
    figure.update_xaxes(title_text="Hour", dtick=8, tickangle=0)
    figure.update_yaxes(title_text="Power (MW)", col=1)
    figure.update_layout(
        title="Output of each generator and demand of its bus",
        template="plotly_white",
        margin={**MARGIN, "t": 90},
        legend={"traceorder": "normal"},
    )
    return figure


def energy_figure(day: Day) -> go.Figure:
    """Plot the energy each bus produces and demands over the day."""
    produced, demanded = np.sum(day["outputs"], axis=0), np.sum(day["demand"], axis=0)
    buses = [f"Bus {bus} · {name}" for bus, name in enumerate(day["generators"])]
    figure = go.Figure()
    for bus, name in enumerate(day["generators"]):
        figure.add_bar(
            x=[buses[bus]],
            y=[produced[bus]],
            name=f"Produced by {name}",
            marker_color=GENERATOR_COLORS[bus],
            offsetgroup="produced",
            text=[f"{produced[bus]:,.0f}"],
        )
    figure.add_bar(
        x=buses,
        y=demanded,
        name="Demanded at the bus",
        marker_color=DEMAND_COLOR,
        offsetgroup="demanded",
        text=[f"{energy:,.0f}" for energy in demanded],
    )
    figure.update_traces(textposition="outside")
    figure.update_layout(
        title="Energy produced and demanded at each bus over the day",
        yaxis_title="Energy (MWh)",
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
            dcc.Graph(id="bus"),
            dcc.Graph(id="energy"),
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
        Output("bus", "figure"),
        Output("energy", "figure"),
        Output("cost", "figure"),
        Input("run", "value"),
    )
    def show_run(run_id: str | None) -> tuple[list[html.Div], go.Figure, go.Figure, go.Figure, go.Figure]:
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
        return tiles, dispatch_figure(day), bus_figure(day), energy_figure(day), cost_figure(day)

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
