from pydantic import BaseModel, ConfigDict


class ProductOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    sku: str
    name: str
    brand: str
    category: str
    performance_score: float | None
    specs: dict


class ProductPage(BaseModel):
    items: list[ProductOut]
    total: int
    limit: int
    offset: int
