import os
from dataclasses import dataclass


@dataclass(frozen=True)
class UISettings:
    api_base_url: str
    request_timeout: float
    ask_timeout: float


def load_settings() -> UISettings:
    return UISettings(
        api_base_url=os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/"),
        request_timeout=float(os.getenv("API_TIMEOUT_SECONDS", "15")),
        # An /ask call runs several LLM rounds plus tools, so it gets a longer budget.
        ask_timeout=float(os.getenv("ASK_TIMEOUT_SECONDS", "180")),
    )
