from fastapi import APIRouter, BackgroundTasks, Query, Response, status
from sqlalchemy import func, select
from sqlalchemy.orm import selectinload

from app.api.deps import ArqPoolDep, EmbedderDep, SessionDep
from app.core.errors import NotFoundError
from app.db.models_rag import Document
from app.rag.documents import create_document, dispatch_indexing
from app.schemas.rag import DocumentCreated, DocumentDetail, DocumentIn, DocumentOut

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("", response_model=DocumentCreated, status_code=status.HTTP_202_ACCEPTED)
async def upload_document(
    payload: DocumentIn,
    session: SessionDep,
    embedder: EmbedderDep,
    arq_pool: ArqPoolDep,
    background: BackgroundTasks,
    response: Response,
) -> DocumentCreated:
    """Store the document and index it asynchronously; poll GET /documents/{id} for status."""
    doc, duplicate = await create_document(session, payload)
    if duplicate:
        response.status_code = status.HTTP_200_OK
    else:
        await dispatch_indexing(doc.id, background=background, embedder=embedder, arq_pool=arq_pool)
    return DocumentCreated(document=DocumentOut.model_validate(doc), duplicate=duplicate)


@router.get("", response_model=list[DocumentOut])
async def list_documents(
    session: SessionDep,
    doc_type: str | None = None,
    product_id: int | None = None,
    doc_status: str | None = Query(None, alias="status"),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
) -> list[DocumentOut]:
    stmt = select(Document).order_by(Document.id.desc()).limit(limit).offset(offset)
    if doc_type:
        stmt = stmt.where(Document.doc_type == doc_type)
    if product_id is not None:
        stmt = stmt.where(Document.product_id == product_id)
    if doc_status:
        stmt = stmt.where(Document.status == doc_status)
    return [DocumentOut.model_validate(d) for d in await session.scalars(stmt)]


@router.get("/stats")
async def document_stats(session: SessionDep) -> dict:
    rows = await session.execute(
        select(
            Document.status, func.count(), func.coalesce(func.sum(Document.chunk_count), 0)
        ).group_by(Document.status)
    )
    return {status_: {"documents": n, "chunks": int(c)} for status_, n, c in rows}


@router.get("/{document_id}", response_model=DocumentDetail)
async def get_document(document_id: int, session: SessionDep) -> DocumentDetail:
    doc = await session.scalar(
        select(Document).where(Document.id == document_id).options(selectinload(Document.chunks))
    )
    if doc is None:
        raise NotFoundError(f"Document {document_id} not found")
    doc.chunks.sort(key=lambda c: c.chunk_index)
    return DocumentDetail.model_validate(doc)


@router.post("/{document_id}/reindex", response_model=DocumentOut, status_code=202)
async def reindex_document(
    document_id: int,
    session: SessionDep,
    embedder: EmbedderDep,
    arq_pool: ArqPoolDep,
    background: BackgroundTasks,
) -> DocumentOut:
    doc = await session.get(Document, document_id)
    if doc is None:
        raise NotFoundError(f"Document {document_id} not found")
    doc.status = "pending"
    await session.commit()
    await dispatch_indexing(doc.id, background=background, embedder=embedder, arq_pool=arq_pool)
    return DocumentOut.model_validate(doc)


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(document_id: int, session: SessionDep) -> None:
    doc = await session.get(Document, document_id)
    if doc is None:
        raise NotFoundError(f"Document {document_id} not found")
    await session.delete(doc)
    await session.commit()
