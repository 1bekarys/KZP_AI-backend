from kzp_ui import charts


def test_num_accepts_rest_strings_and_numbers():
    assert charts.num("621230.00") == 621230.0
    assert charts.num(5) == 5.0
    assert charts.num(None) is None
    assert charts.num("n/a") is None


def test_fmt_kzt_groups_thousands_with_spaces():
    assert charts.fmt_kzt("621230.40") == "621 230 ₸"
    assert charts.fmt_kzt(None) == "—"


def test_store_colors_follow_the_entity_not_the_order():
    a = charts.store_colors(["Steppe Electronics", "AlmaTech"])
    b = charts.store_colors(["AlmaTech", "Saryarka Digital", "Steppe Electronics", "New Shop"])
    assert a["AlmaTech"] == b["AlmaTech"] == charts.SERIES[0]
    assert a["Steppe Electronics"] == b["Steppe Electronics"] == charts.SERIES[2]
    assert b["New Shop"] == charts.SERIES[3]


def test_store_colors_fold_overflow_into_gray():
    names = [f"Shop {i}" for i in range(10)]
    colors = charts.store_colors(names)
    assert colors["Shop 9"] == charts.OTHER
    assert len({colors[n] for n in names[:5]}) == 5


def test_price_history_figure_gaps_out_of_stock_days(history_rest):
    fig = charts.price_history_figure(history_rest)
    by_name = {t.name: t for t in fig.data}
    assert set(by_name) == {"Steppe Electronics", "AlmaTech", "Минимум по рынку"}
    assert list(by_name["Steppe Electronics"].y) == [510000.0, 500000.0, None]
    assert list(by_name["Минимум по рынку"].y) == [500000.0, 490000.0, 480000.0]
    assert fig.layout.hovermode == "x unified"


def test_price_history_table_has_a_row_per_day(history_rest):
    table = charts.price_history_table(history_rest)
    assert list(table["День"]) == ["2026-09-03", "2026-09-02", "2026-09-01"]
    assert table.loc[0, "AlmaTech, ₸"] == 480000.0


def test_price_drops_figure_puts_largest_drop_on_top(drops_result):
    fig = charts.price_drops_figure(drops_result)
    bar = fig.data[0]
    assert list(bar.y) == ["Pixel 11", "Galaxy S26"]  # plotly draws the last bar on top
    assert bar.text[-1] == "−20,0%"


def test_best_value_figure_ranks_first_on_top(best_value_result):
    fig = charts.best_value_figure(best_value_result)
    assert fig.data[0].y[-1] == "1. Pixel 11"
    assert fig.data[0].x[-1] == 3977.27


def test_trace_steps_are_sequential(ask_response):
    steps = charts.trace_steps(ask_response["trace"])
    assert [s["kind"] for s in steps] == ["LLM", "SQL", "RAG", "LLM"]
    assert [s["start_ms"] for s in steps] == [0, 1000.0, 1030.0, 1050.0]
    assert steps[2]["is_error"] is True


def test_trace_timeline_has_one_trace_per_step_kind(ask_response):
    fig = charts.trace_timeline_figure(ask_response["trace"])
    assert [t.name for t in fig.data] == ["LLM", "SQL", "RAG"]


def test_evidence_charts_only_for_cited_chartable_sql(ask_response):
    out = charts.evidence_charts(ask_response)
    assert [eid for eid, *_ in out] == ["Q1", "Q2"]
    ask_response["citations"] = ask_response["citations"][:1]
    assert [eid for eid, *_ in charts.evidence_charts(ask_response)] == ["Q1"]


def test_rag_scores_figure_marks_threshold():
    trace = {
        "min_score": 0.2,
        "hits": [
            {"rank": 1, "score": 0.54, "document_title": "Обзор", "heading": "Обзор > Камера"},
            {"rank": 2, "score": 0.31, "document_title": "Заметка", "heading": None},
        ],
    }
    fig = charts.rag_scores_figure(trace)
    assert fig.data[0].y[-1] == "#1 Камера"
    assert fig.data[0].y[0] == "#2 Заметка"  # no heading: falls back to the title
    assert fig.layout.shapes[0].x0 == 0.2
