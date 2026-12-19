"""Thin synchronous client for the backend REST API.

The UI never talks to the database or the LLM directly: everything goes through
the same public endpoints a third-party client would use.
"""

from typing import Any

import httpx


class ApiError(Exception):
    """Backend returned an error or could not be reached."""

    def __init__(self, message: str, status: int | None = None, code: str | None = None):
        super().__init__(message)
        self.message = message
        self.status = status
        self.code = code


def _error_message(resp: httpx.Response) -> tuple[str, str | None]:
    try:
        body = resp.json()
    except ValueError:
        return resp.text[:300] or resp.reason_phrase, None
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict):
            return str(err.get("message", err)), err.get("code")
        detail = body.get("detail")
        if isinstance(detail, list):  # FastAPI validation errors
            return "; ".join(str(d.get("msg", d)) for d in detail), "validation_error"
        if detail is not None:
            return str(detail), None
    return str(body)[:300], None


class ApiClient:
    def __init__(
        self,
        base_url: str,
        timeout: float = 15.0,
        ask_timeout: float = 180.0,
        transport: httpx.BaseTransport | None = None,
    ):
        self._ask_timeout = ask_timeout
        self._http = httpx.Client(base_url=base_url, timeout=timeout, transport=transport)

    def close(self) -> None:
        self._http.close()

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        try:
            resp = self._http.request(method, path, **kwargs)
        except httpx.TimeoutException as exc:
            raise ApiError(f"Backend did not answer in time ({path})") from exc
        except httpx.HTTPError as exc:
            raise ApiError(f"Backend is unreachable: {exc}") from exc
        if resp.status_code >= 400:
            message, code = _error_message(resp)
            raise ApiError(message, status=resp.status_code, code=code)
        if resp.status_code == 204:
            return None
        return resp.json()

    @staticmethod
    def _params(**kwargs: Any) -> dict[str, Any]:
        return {k: v for k, v in kwargs.items() if v is not None and v != ""}

    # ---------- health ----------

    def ready(self) -> dict:
        try:
            resp = self._http.get("/health/ready")
        except httpx.HTTPError as exc:
            raise ApiError(f"Backend is unreachable: {exc}") from exc
        return resp.json()

    # ---------- catalog & analytics ----------

    def categories(self) -> list[str]:
        return self._request("GET", "/api/v1/products/categories")

    def products(self, q: str | None = None, category: str | None = None, limit: int = 100) -> dict:
        return self._request(
            "GET", "/api/v1/products", params=self._params(q=q, category=category, limit=limit)
        )

    def price_history(self, product_id: int, days: int = 90) -> dict:
        return self._request("GET", f"/api/v1/products/{product_id}/prices", params={"days": days})

    def price_drops(
        self, min_drop_pct: float, days: int, category: str | None = None, limit: int = 20
    ) -> dict:
        params = self._params(min_drop_pct=min_drop_pct, days=days, category=category, limit=limit)
        return self._request("GET", "/api/v1/analytics/price-drops", params=params)

    def best_value(self, category: str, limit: int = 10) -> dict:
        return self._request(
            "GET", "/api/v1/analytics/best-value", params={"category": category, "limit": limit}
        )

    # ---------- RAG ----------

    def documents(self, limit: int = 100) -> list[dict]:
        return self._request("GET", "/api/v1/documents", params={"limit": limit})

    def rag_search(
        self,
        query: str,
        top_k: int | None = None,
        min_score: float | None = None,
        doc_type: str | None = None,
    ) -> dict:
        body = self._params(query=query, top_k=top_k, min_score=min_score, doc_type=doc_type)
        return self._request("POST", "/api/v1/rag/search", json=body)

    # ---------- LLM ----------

    def ask(self, question: str, debug: bool = True) -> dict:
        return self._request(
            "POST",
            "/api/v1/ask",
            json={"question": question, "debug": debug},
            timeout=self._ask_timeout,
        )
