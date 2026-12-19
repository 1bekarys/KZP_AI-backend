"""Pure functions: API JSON -> Plotly figures and table views.

No Streamlit here, so every chart is unit-testable. The same builders serve the
analytics pages and the charts attached to /ask answers (AskResponse.data holds
the raw SQL results the answer cites).

Palette: the validated categorical order from the dataviz reference instance.
Colors follow the entity (a store keeps its color on every chart), never rank.
"""

from collections.abc import Iterable
from typing import Any

import pandas as pd
import plotly.graph_objects as go

SERIES = [
    "#257de0",  # blue
    "#f47230",  # orange
    "#00b894",  # aqua
    "#f2a600",  # yellow
    "#ee7fac",  # magenta
    "#008a17",  # green
    "#6a4ce2",  # violet
    "#ec4647",  # red
]
OTHER = "#9c9c9c"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#ebebeb"
SURFACE = "#ffffff"
MARKET_BAND = "rgba(25, 25, 25, 0.16)"  # market minimum: a summary, not a category

# Seeded stores get the first three slots: the only ones that stay CVD-safe for every pair.
KNOWN_STORES = ["AlmaTech", "Saryarka Digital", "Steppe Electronics"]

KIND_COLORS = {"LLM": SERIES[0], "SQL": SERIES[1], "RAG": SERIES[2]}


def num(value: Any) -> float | None:
    """REST returns Decimal as strings, /ask data returns numbers: accept both."""
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def fmt_kzt(value: Any) -> str:
    v = num(value)
    if v is None:
        return "—"
    return f"{v:,.0f} ₸".replace(",", " ")


def store_colors(stores: Iterable[str]) -> dict[str, str]:
    """Stable store -> color map. Known stores keep fixed slots; others follow in name order."""
    names = set(stores)
    extras = sorted(names - set(KNOWN_STORES))
    slots = {name: i for i, name in enumerate(KNOWN_STORES)}
    slots |= {name: len(KNOWN_STORES) + i for i, name in enumerate(extras)}
    return {n: SERIES[slots[n]] if slots[n] < len(SERIES) else OTHER for n in names}


def _base_layout(fig: go.Figure, *, height: int = 380, y_title: str | None = None) -> go.Figure:
    fig.update_layout(
        height=height,
        template="none",
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font={"family": "Inter, Segoe UI, sans-serif", "size": 13, "color": TEXT},
        margin={"l": 8, "r": 16, "t": 36, "b": 8},
        separators=", ",  # decimal ",", thousands " "  ->  621 230
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "x": 0,
            "font": {"color": TEXT_2},
        },
        hoverlabel={"bgcolor": SURFACE, "bordercolor": GRID, "font": {"color": TEXT}},
    )
    fig.update_xaxes(showgrid=False, linecolor=GRID, tickfont={"color": TEXT_2}, automargin=True)
    fig.update_yaxes(
        gridcolor=GRID,
        zeroline=False,
        linecolor=GRID,
        tickfont={"color": TEXT_2},
        title={"text": y_title, "font": {"color": TEXT_2}} if y_title else None,
        automargin=True,
    )
    return fig


def _room_for_labels(fig: go.Figure, values: list[float | None], factor: float = 1.18) -> None:
    """Outside bar labels need headroom past the longest bar, or they get clipped."""
    top = max((v for v in values if v is not None), default=0)
    if top > 0:
        fig.update_xaxes(range=[0, top * factor])
    fig.update_layout(margin={"t": 8})


# ---------- price history ----------


def price_history_figure(history: dict) -> go.Figure:
    """Daily price per store plus the market minimum, one shared ₸ axis."""
    fig = go.Figure()
    stores = [s["store"] for s in history.get("by_store", [])]
    colors = store_colors(stores)

    # Market minimum first, as a wide translucent band, so the cheapest store's line
    # stays visible on top of it instead of being hidden underneath.
    daily = history.get("daily", [])
    if daily:
        fig.add_trace(
            go.Scatter(
                x=[d["day"] for d in daily],
                y=[num(d["min_price"]) for d in daily],
                name="Минимум по рынку",
                mode="lines",
                line={"width": 8, "color": MARKET_BAND},
                hovertemplate="%{y:,.0f} ₸",
            )
        )

    for series in history.get("by_store", []):
        # Out-of-stock days are gaps, not prices: the series breaks instead of lying.
        points = series["points"]
        fig.add_trace(
            go.Scatter(
                x=[p["day"] for p in points],
                y=[num(p["price"]) if p.get("in_stock", True) else None for p in points],
                name=series["store"],
                mode="lines",
                line={"width": 2, "color": colors[series["store"]]},
                connectgaps=False,
                hovertemplate="%{y:,.0f} ₸",
            )
        )

    _base_layout(fig)
    fig.update_layout(hovermode="x unified")
    fig.update_yaxes(tickformat=",.0f", ticksuffix=" ₸")
    fig.update_xaxes(showspikes=True, spikemode="across", spikethickness=1, spikecolor=TEXT_2)
    return fig


def price_history_table(history: dict) -> pd.DataFrame:
    rows: dict[str, dict[str, Any]] = {}
    for d in history.get("daily", []):
        rows.setdefault(d["day"], {"День": d["day"]})["Минимум по рынку, ₸"] = num(d["min_price"])
    for series in history.get("by_store", []):
        for p in series["points"]:
            price = num(p["price"]) if p.get("in_stock", True) else None
            rows.setdefault(p["day"], {"День": p["day"]})[f"{series['store']}, ₸"] = price
    return pd.DataFrame(sorted(rows.values(), key=lambda r: r["День"], reverse=True))


# ---------- price drops ----------


def price_drops_figure(result: dict) -> go.Figure:
    items = sorted(result.get("items", []), key=lambda i: i["drop_pct"])  # largest drop on top
    names = [i["product"]["name"] for i in items]
    fig = go.Figure(
        go.Bar(
            x=[i["drop_pct"] for i in items],
            y=names,
            orientation="h",
            marker={"color": SERIES[0], "cornerradius": 4},
            text=[f"−{i['drop_pct']:.1f}%".replace(".", ",") for i in items],
            textposition="outside",
            textfont={"color": TEXT},
            cliponaxis=False,
            customdata=[
                [fmt_kzt(i["baseline_price"]), fmt_kzt(i["current_price"]), i["baseline_day"]]
                for i in items
            ],
            hovertemplate="<b>%{y}</b><br>было %{customdata[0]} (%{customdata[2]})"
            "<br>стало %{customdata[1]}<br>снижение %{x:.1f}%<extra></extra>",
        )
    )
    _base_layout(fig, height=max(220, 44 * len(items) + 60))
    fig.update_layout(bargap=0.35, showlegend=False)
    _room_for_labels(fig, [i["drop_pct"] for i in items])
    fig.update_xaxes(
        title={"text": "Снижение цены, %", "font": {"color": TEXT_2}},
        showgrid=True,
        gridcolor=GRID,
        rangemode="tozero",
    )
    fig.update_yaxes(gridcolor="rgba(0,0,0,0)")
    return fig


def price_drops_table(result: dict) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Товар": i["product"]["name"],
                "Категория": i["product"]["category"],
                "Было, ₸": num(i["baseline_price"]),
                "Дата базы": i["baseline_day"],
                "Сейчас, ₸": num(i["current_price"]),
                "Снижение, ₸": num(i["drop_abs"]),
                "Снижение, %": i["drop_pct"],
            }
            for i in result.get("items", [])
        ]
    )


# ---------- best value ----------


def best_value_figure(result: dict) -> go.Figure:
    """₸ per performance point; lower is better, so rank 1 sits on top."""
    items = sorted(result.get("items", []), key=lambda i: i["rank"], reverse=True)
    fig = go.Figure(
        go.Bar(
            x=[num(i["price_per_point"]) for i in items],
            y=[f"{i['rank']}. {i['product']['name']}" for i in items],
            orientation="h",
            marker={"color": SERIES[0], "cornerradius": 4},
            text=[fmt_kzt(i["price_per_point"]) for i in items],
            textposition="outside",
            textfont={"color": TEXT},
            cliponaxis=False,
            customdata=[[fmt_kzt(i["current_price"]), i["performance_score"]] for i in items],
            hovertemplate="<b>%{y}</b><br>цена %{customdata[0]}<br>"
            "производительность %{customdata[1]}<br>%{x:,.0f} ₸ за балл<extra></extra>",
        )
    )
    _base_layout(fig, height=max(220, 44 * len(items) + 60))
    fig.update_layout(bargap=0.35, showlegend=False)
    _room_for_labels(fig, [num(i["price_per_point"]) for i in items], factor=1.25)
    fig.update_xaxes(tickformat=",.0f")
    fig.update_xaxes(
        title={
            "text": "₸ за балл производительности",
            "font": {"color": TEXT_2},
        },
        showgrid=True,
        gridcolor=GRID,
    )
    fig.update_yaxes(gridcolor="rgba(0,0,0,0)")
    return fig


def best_value_table(result: dict) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Место": i["rank"],
                "Товар": i["product"]["name"],
                "Цена, ₸": num(i["current_price"]),
                "Производительность": i["performance_score"],
                "₸ за балл": num(i["price_per_point"]),
            }
            for i in result.get("items", [])
        ]
    )


# ---------- RAG ----------


def _section(hit: dict) -> str:
    """Last part of a heading path like 'Review > Camera'; the title is in the hover."""
    heading = hit.get("heading") or hit["document_title"]
    return heading.split(" > ")[-1]


def _short(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def rag_scores_figure(trace: dict) -> go.Figure:
    hits = list(reversed(trace.get("hits", [])))  # rank 1 on top
    labels = [f"#{h['rank']} {_short(_section(h), 38)}" for h in hits]
    fig = go.Figure(
        go.Bar(
            x=[h["score"] for h in hits],
            y=labels,
            orientation="h",
            marker={"color": SERIES[2], "cornerradius": 4},
            text=[f"{h['score']:.3f}" for h in hits],
            textposition="outside",
            textfont={"color": TEXT},
            cliponaxis=False,
            customdata=[[h["document_title"], h.get("heading") or ""] for h in hits],
            hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}<br>cosine %{x:.3f}"
            "<extra></extra>",
        )
    )
    _base_layout(fig, height=max(200, 40 * len(hits) + 70))
    min_score = trace.get("min_score")
    if min_score is not None:
        fig.add_vline(
            x=min_score,
            line={"color": TEXT_2, "width": 1, "dash": "dash"},
            layer="below",
            annotation_text=f"min_score {min_score}",
            annotation_position="top",
            annotation_font_color=TEXT_2,
        )
    fig.update_layout(bargap=0.35, showlegend=False, margin={"t": 28})
    fig.update_xaxes(
        title={"text": "Косинусная близость", "font": {"color": TEXT_2}},
        range=[0, 1],
        showgrid=True,
        gridcolor=GRID,
    )
    fig.update_yaxes(gridcolor="rgba(0,0,0,0)")
    return fig


# ---------- /ask: trace & evidence charts ----------


def trace_steps(trace: dict) -> list[dict]:
    """Flatten the orchestration into a sequential list of steps with start offsets.

    The trace records durations per LLM round and per tool call; steps run
    sequentially (LLM round r, then its tools), so starts are cumulative.
    """
    tools_by_round: dict[int, list[dict]] = {}
    for t in trace.get("tool_calls", []):
        tools_by_round.setdefault(t["round"], []).append(t)

    steps, t0 = [], 0.0
    for call in sorted(trace.get("llm_calls", []), key=lambda c: c["round"]):
        steps.append(
            {
                "kind": "LLM",
                "label": f"LLM, раунд {call['round']}",
                "start_ms": t0,
                "duration_ms": call["duration_ms"],
                "detail": f"stop={call['stop_reason']}, in={call['input_tokens']}, "
                f"out={call['output_tokens']}, cache={call['cache_read_tokens']}",
                "is_error": False,
            }
        )
        t0 += call["duration_ms"]
        for tool in tools_by_round.get(call["round"], []):
            kind = "RAG" if tool["name"] == "search_documents" else "SQL"
            steps.append(
                {
                    "kind": kind,
                    "label": f"{tool['name']}",
                    "start_ms": t0,
                    "duration_ms": tool["duration_ms"],
                    "detail": ", ".join(f"{k}={v}" for k, v in tool["input"].items()),
                    "is_error": tool["is_error"],
                }
            )
            t0 += tool["duration_ms"]
    return steps


def trace_timeline_figure(trace: dict) -> go.Figure:
    steps = trace_steps(trace)
    fig = go.Figure()
    y_labels = [f"{i + 1}. {s['label']}" for i, s in enumerate(steps)]
    for kind, color in KIND_COLORS.items():
        idx = [i for i, s in enumerate(steps) if s["kind"] == kind]
        if not idx:
            continue
        fig.add_trace(
            go.Bar(
                name=kind,
                orientation="h",
                base=[steps[i]["start_ms"] for i in idx],
                x=[max(steps[i]["duration_ms"], 1) for i in idx],
                y=[y_labels[i] for i in idx],
                marker={
                    "color": color,
                    "cornerradius": 4,
                    "pattern": {"shape": ["/" if steps[i]["is_error"] else "" for i in idx]},
                },
                customdata=[[steps[i]["duration_ms"], steps[i]["detail"]] for i in idx],
                hovertemplate="<b>%{y}</b><br>%{customdata[0]:.0f} мс<br>%{customdata[1]}"
                "<extra></extra>",
            )
        )
    _base_layout(fig, height=max(200, 36 * len(steps) + 80))
    fig.update_layout(bargap=0.3, barmode="overlay")
    fig.update_yaxes(
        categoryorder="array", categoryarray=list(reversed(y_labels)), gridcolor="rgba(0,0,0,0)"
    )
    fig.update_xaxes(
        title={"text": "мс от начала запроса", "font": {"color": TEXT_2}},
        showgrid=True,
        gridcolor=GRID,
    )
    return fig


CHART_BUILDERS = {
    "get_price_history": (price_history_figure, price_history_table),
    "find_price_drops": (price_drops_figure, price_drops_table),
    "rank_best_value": (best_value_figure, best_value_table),
}


def evidence_charts(response: dict) -> list[tuple[str, str, go.Figure, pd.DataFrame]]:
    """(evidence id, title, figure, table) for every chartable SQL result the answer cites."""
    tools = {c["id"]: c for c in response.get("citations", [])}
    out = []
    for eid, data in response.get("data", {}).items():
        citation = tools.get(eid)
        if citation is None or citation["tool"] not in CHART_BUILDERS:
            continue
        make_fig, make_table = CHART_BUILDERS[citation["tool"]]
        out.append((eid, citation["summary"], make_fig(data), make_table(data)))
    return out
