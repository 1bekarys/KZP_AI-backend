from app.core.errors import DomainError


class LLMUnavailableError(DomainError):
    """LLM is disabled or has no credentials."""

    status_code = 503


class LLMFailedError(DomainError):
    """The LLM call or its output failed."""

    status_code = 502
