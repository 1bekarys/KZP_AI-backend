from fastapi import APIRouter, Query

from app.api.deps import SessionDep
from app.core.errors import NotFoundError
from app.repositories.products import ProductRepository
from app.schemas.products import ProductOut, ProductPage

router = APIRouter(prefix="/products", tags=["products"])


@router.get("", response_model=ProductPage)
async def list_products(
    session: SessionDep,
    q: str | None = Query(None, description="Name search, all words must match"),
    category: str | None = None,
    brand: str | None = None,
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
) -> ProductPage:
    items, total = await ProductRepository(session).search(
        query=q, category=category, brand=brand, limit=limit, offset=offset
    )
    return ProductPage(
        items=[ProductOut.model_validate(p) for p in items], total=total, limit=limit, offset=offset
    )


@router.get("/categories", response_model=list[str])
async def list_categories(session: SessionDep) -> list[str]:
    return await ProductRepository(session).categories()


@router.get("/{product_id}", response_model=ProductOut)
async def get_product(product_id: int, session: SessionDep) -> ProductOut:
    product = await ProductRepository(session).get(product_id)
    if product is None:
        raise NotFoundError(f"Product {product_id} not found")
    return ProductOut.model_validate(product)
