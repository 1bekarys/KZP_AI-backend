from app.llm.grounding import check_grounding, parse_numbers


def test_parse_numbers_ru_formats():
    nums = [
        v for _, v in parse_numbers("цена 650 000 ₸, было 715 230,50 ₸, упала на 20,5% за 3 мес")
    ]
    assert nums == [650000.0, 715230.5, 20.5, 3.0]


def test_citations_are_not_numbers():
    assert parse_numbers("подешевел [Q12] и [D3], Galaxy S26") == []


def test_supported_numbers_pass_with_rounding_and_sign():
    evidence = [{"stats": {"start_price": 650000, "change_pct": -12.34, "change_abs": -80210}}]
    report = check_grounding(
        "Цена снизилась с 650 000 ₸ на 80 210 ₸ (на 12,3%) [Q1]", evidence, "вопрос", {"Q1"}
    )
    assert report.passed, report
    assert report.numbers_checked == 3
    assert not report.uncited


def test_hallucinated_number_and_unknown_citation_fail():
    evidence = [{"price": 650000}]
    report = check_grounding("Сейчас 599 990 ₸ [Q1], см. [D7]", evidence, "", {"Q1"})
    assert not report.passed
    assert report.unsupported_numbers == ["599 990"]
    assert report.unknown_citations == ["D7"]


def test_numbers_from_question_and_small_ints_allowed():
    report = check_grounding(
        "Товары, подешевевшие на 15% за 3 месяца: нет таких [Q1]", [{}], "упала на 15%", {"Q1"}
    )
    assert report.passed
    assert report.numbers_checked == 0  # 15 is small, 3 is small


def test_numbers_inside_evidence_strings_count():
    report = check_grounding(
        "iPhone 18 128GB [Q1]", [{"name": "Apple iPhone 18 128GB"}], "", {"Q1"}
    )
    assert report.passed
