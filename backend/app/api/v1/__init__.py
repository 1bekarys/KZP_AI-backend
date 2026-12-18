from fastapi import APIRouter

from app.api.v1 import analytics, prices, products

router = APIRouter(prefix="/api/v1")
router.include_router(products.router)
router.include_router(prices.router)
router.include_router(analytics.router)
