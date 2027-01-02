from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import plotly.graph_objects as go
from plotly.colors import sample_colorscale

from litrl.env.unit_commitment import DEMAND_COLOR, GENERATOR_COLORS

if TYPE_CHECKING:
    from litrl.algo.unit_commitment.interface import Results, UnitCommitmentInput

COST_COLORS = [[0.0, "#fbd3bd"], [0.5, "#f47230"], [1.0, "#8f3a0d"]]  # from the plan's lowest marginal cost up
LOADING_COLORS = [[0.0, "#b6d5f8"], [0.5, "#338ced"], [1.0, "#0e3d7e"]]  # from an empty line to a full one
CAPACITY_COLOR = "#d0d0d0"
TEXT_COLOR = "#191919"
FIGURE_WIDTH = 1100
FIGURE_HEIGHT = 930
# Of the gauge of a bus from the centre, where the buses sit at 1: further to the side than up or down, as it is wide.
GAUGE_DISTANCE = np.array([1.75, 1.6])
GAUGE_WIDTH = 0.8  # of the gauge of the largest generator, in the unit of the axes
GAUGE_HEIGHT = 0.1
GAUGE_KEY = "Gauge of a bus: grey = capacity, colour = output, dotted = minimum output, dark tick = demand"


def network_figure(unit_commitment_input: UnitCommitmentInput, results: Results, hour: int) -> go.Figure:
    """Draw the network in one hour of the plan.

    Each bus has a gauge: how much of its capacity the generator produces, its minimum output, and the demand of
    the bus on the same scale. Under it stands the imbalance of the bus, what it has above or below its demand. The
    number in a bus is what one more MW costs there in $/MWh, and colours it between the lowest and the highest of
    the plan. Each line shows what it carries, coloured by how full it is.
    """
    network = unit_commitment_input.network
    # The buses are drawn evenly around a circle, the first one at the top.
    around_circle = np.pi / 2 - 2 * np.pi * np.arange(network.n_buses) / network.n_buses
    x, y = np.cos(around_circle), np.sin(around_circle)
    produced = results.output[hour]
    demand = unit_commitment_input.demand[hour]
    imbalance = results.imbalance[hour]

    figure = go.Figure()
    for sender, receiver in zip(*np.nonzero(results.line_flow[hour] >= 0), strict=True):
        capacity = network.capacity[sender, receiver]
        if capacity == 0 or (results.line_flow[hour, sender, receiver] == 0 and sender > receiver):
            continue
        flow = results.line_flow[hour, sender, receiver]
        full = bool(np.isclose(flow, capacity))
        color = sample_colorscale(LOADING_COLORS, [float(np.clip(flow / capacity, 0, 1))])[0]
        figure.add_scatter(
            x=x[[sender, receiver]],
            y=y[[sender, receiver]],
            mode="lines",
            line={"color": color, "width": 4 if full else 2},
            hoverinfo="skip",
        )
        if flow > 0:
            # An arrow near the receiving end of the line, clear of the label in the middle.
            start, end = 0.7, 0.85
            figure.add_annotation(
                x=x[sender] + end * (x[receiver] - x[sender]),
                y=y[sender] + end * (y[receiver] - y[sender]),
                ax=x[sender] + start * (x[receiver] - x[sender]),
                ay=y[sender] + start * (y[receiver] - y[sender]),
                xref="x",
                yref="y",
                axref="x",
                ayref="y",
                text="",
                arrowhead=2,
                arrowsize=1.5,
                arrowwidth=2,
                arrowcolor=color,
            )
        figure.add_annotation(
            x=(x[sender] + x[receiver]) / 2,
            y=(y[sender] + y[receiver]) / 2,
            text=f"{flow:.0f} / {capacity:.0f} MW",
            showarrow=False,
            bgcolor="white",
            font={"color": TEXT_COLOR},
        )
    lowest_cost, highest_cost = results.marginal_cost.min(), results.marginal_cost.max()
    dark_marker = results.marginal_cost[hour] > (lowest_cost + highest_cost) / 2
    figure.add_scatter(
        x=x,
        y=y,
        mode="markers+text",
        text=[f"{cost:.0f}" for cost in results.marginal_cost[hour]],
        textposition="middle center",
        textfont={"color": np.where(dark_marker, "white", TEXT_COLOR), "size": 11},
        marker={
            "color": results.marginal_cost[hour],
            "cmin": lowest_cost,
            "cmax": highest_cost,
            "colorscale": COST_COLORS,
            "showscale": True,
            "colorbar": {"title": {"text": "Marginal cost ($/MWh)"}, "thickness": 14, "len": 0.42, "y": 0.26},
            "size": 34,
            "line": {"color": TEXT_COLOR, "width": 1},
        },
        hoverinfo="skip",
    )
    # A trace without points, for the colour bar of the lines.
    figure.add_scatter(
        x=[None],
        y=[None],
        mode="markers",
        marker={
            "color": [0, 1],
            "cmin": 0,
            "cmax": 1,
            "colorscale": LOADING_COLORS,
            "showscale": True,
            "colorbar": {
                "title": {"text": "Line loading"},
                "tickformat": ".0%",
                "thickness": 14,
                "len": 0.42,
                "y": 0.76,
            },
        },
        hoverinfo="skip",
    )
    min_output, max_output = unit_commitment_input.min_output, unit_commitment_input.max_output
    per_mw = GAUGE_WIDTH / np.nanmax(max_output)
    for bus in range(network.n_buses):
        left, middle = GAUGE_DISTANCE[0] * x[bus] - GAUGE_WIDTH / 2, GAUGE_DISTANCE[1] * y[bus]
        bottom, top = middle - GAUGE_HEIGHT / 2, middle + GAUGE_HEIGHT / 2
        has_generator = not np.isnan(max_output[bus])
        if has_generator:
            for reach, color in ((max_output[bus], CAPACITY_COLOR), (produced[bus], GENERATOR_COLORS[bus])):
                figure.add_shape(
                    type="rect",
                    x0=left,
                    x1=left + reach * per_mw,
                    y0=bottom,
                    y1=top,
                    fillcolor=color,
                    line={"width": 0},
                )
            minimum = left + min_output[bus] * per_mw
            figure.add_shape(
                type="line",
                x0=minimum,
                x1=minimum,
                y0=bottom,
                y1=top,
                line={"color": "white", "width": 2, "dash": "dot"},
            )
        demanded = left + demand[bus] * per_mw
        figure.add_shape(
            type="line",
            x0=demanded,
            x1=demanded,
            y0=bottom - GAUGE_HEIGHT / 2,
            y1=top + GAUGE_HEIGHT / 2,
            line={"color": DEMAND_COLOR, "width": 3},
        )
        below = [f"produces {produced[bus]:.0f} of {max_output[bus]:.0f} MW"] if has_generator else []
        if not np.isclose(imbalance[bus], 0):
            below.append(f"imbalance {imbalance[bus]:+.0f} MW")
        labels = (
            (left, top + 5 * GAUGE_HEIGHT / 2, "left", "bottom", f"<b>Bus {bus}</b>"),
            (demanded, top + GAUGE_HEIGHT / 2, "center", "bottom", f"demand {demand[bus]:.0f} MW"),
            (left, bottom - GAUGE_HEIGHT / 4, "left", "top", "<br>".join(below)),
        )
        for label_x, label_y, xanchor, yanchor, text in labels:
            figure.add_annotation(
                x=label_x,
                y=label_y,
                xanchor=xanchor,
                yanchor=yanchor,
                text=text,
                showarrow=False,
                font={"color": TEXT_COLOR},
            )
    figure.add_annotation(
        x=0,
        y=1,
        xref="paper",
        yref="paper",
        xanchor="left",
        yanchor="bottom",
        text=GAUGE_KEY,
        showarrow=False,
        font={"color": TEXT_COLOR, "size": 11},
    )
    figure.update_xaxes(visible=False, range=[-2.35, 2.35])
    figure.update_yaxes(visible=False, range=[-2.1, 2.3], scaleanchor="x")
    figure.update_layout(
        title_text=f"Hour {hour}",
        template="plotly_white",
        showlegend=False,
        width=FIGURE_WIDTH,
        height=FIGURE_HEIGHT,
        margin={"l": 20, "r": 20, "t": 70, "b": 20},
    )
    return figure
