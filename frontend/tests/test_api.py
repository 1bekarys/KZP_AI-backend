import json

import httpx
import pytest

from kzp_ui.api import ApiClient, ApiError


def make_client(handler) -> ApiClient:
    return ApiClient("http://api", transport=httpx.MockTransport(handler))


def test_query_params_drop_empty_values():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        return httpx.Response(200, json={"items": []})

    make_client(handler).price_drops(min_drop_pct=15, days=30, category=None)
    assert seen["url"] == "http://api/api/v1/analytics/price-drops?min_drop_pct=15&days=30&limit=20"


def test_ask_posts_question_with_debug():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        seen["timeout"] = request.extensions["timeout"]["read"]
        return httpx.Response(200, json={"answer": "ok"})

    client = ApiClient("http://api", ask_timeout=99, transport=httpx.MockTransport(handler))
    assert client.ask("Сколько стоит?")["answer"] == "ok"
    assert seen["body"] == {"question": "Сколько стоит?", "debug": True}
    assert seen["timeout"] == 99


@pytest.mark.parametrize(
    ("status", "body", "message"),
    [
        (
            503,
            {"detail": "LLM credentials are not configured"},
            "LLM credentials are not configured",
        ),
        (404, {"detail": "Product 9 not found"}, "Product 9 not found"),
        (422, {"detail": [{"msg": "field required"}]}, "field required"),
    ],
)
def test_errors_carry_status_and_backend_message(status, body, message):
    client = make_client(lambda _: httpx.Response(status, json=body))
    with pytest.raises(ApiError) as exc:
        client.price_history(9)
    assert exc.value.status == status
    assert exc.value.message == message


def test_network_failure_is_an_api_error_without_status():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(ApiError) as exc:
        make_client(handler).categories()
    assert exc.value.status is None
