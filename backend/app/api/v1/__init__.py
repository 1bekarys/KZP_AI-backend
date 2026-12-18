from fastapi import APIRouter

from app.api.v1 import analytics, ask, documents, prices, products, rag

router = APIRouter(prefix="/api/v1")
router.include_router(products.router)
router.include_router(prices.router)
router.include_router(analytics.router)
router.include_router(documents.router)
router.include_router(rag.router)
router.include_router(ask.router)
