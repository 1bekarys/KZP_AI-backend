from fastapi import APIRouter, Request

from app.api.deps import CacheDep, EmbedderDep, SessionDep
from app.llm.errors import LLMUnavailableError
from app.llm.orchestrator import Orchestrator
from app.schemas.ask import AskIn, AskResponse

router = APIRouter(tags=["ask"])


@router.post("/ask", response_model=AskResponse, response_model_exclude_none=False)
async def ask(
    payload: AskIn,
    request: Request,
    session: SessionDep,
    cache: CacheDep,
    embedder: EmbedderDep,
) -> AskResponse:
    """Natural-language question -> tools (SQL analytics, RAG) -> cited, grounded answer.

    `debug=true` adds the orchestration trace: every LLM call (tokens, stop reason,
    latency) and every tool call with its input and output.
    """
    llm = getattr(request.app.state, "llm", None)
    if llm is None:
        raise LLMUnavailableError("LLM is disabled (LLM_ENABLED=false)")
    return await Orchestrator(session, cache, embedder, llm).ask(
        payload.question, debug=payload.debug
    )
