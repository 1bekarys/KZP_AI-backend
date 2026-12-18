from datetime import date, datetime
from decimal import Decimal

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Numeric,
    String,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base


class Store(Base):
    __tablename__ = "stores"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(100), unique=True)
    website: Mapped[str | None] = mapped_column(String(255))


class Product(Base):
    __tablename__ = "products"

    id: Mapped[int] = mapped_column(primary_key=True)
    sku: Mapped[str] = mapped_column(String(64), unique=True)
    name: Mapped[str] = mapped_column(String(255), index=True)
    brand: Mapped[str] = mapped_column(String(100), index=True)
    category: Mapped[str] = mapped_column(String(50), index=True)
    # Normalized benchmark score (0-100) used for price/performance ranking.
    performance_score: Mapped[float | None] = mapped_column(Float)
    specs: Mapped[dict] = mapped_column(JSONB, default=dict, server_default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    prices: Mapped[list["PricePoint"]] = relationship(back_populates="product")

    __table_args__ = (
        CheckConstraint(
            "performance_score IS NULL OR (performance_score > 0 AND performance_score <= 100)",
            name="performance_score_range",
        ),
    )


class PricePoint(Base):
    """One observed price of a product in a store on a given day."""

    __tablename__ = "price_points"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    product_id: Mapped[int] = mapped_column(ForeignKey("products.id", ondelete="CASCADE"))
    store_id: Mapped[int] = mapped_column(ForeignKey("stores.id", ondelete="CASCADE"))
    price: Mapped[Decimal] = mapped_column(Numeric(12, 2))
    currency: Mapped[str] = mapped_column(String(3), default="KZT", server_default="KZT")
    observed_on: Mapped[date] = mapped_column(Date)
    in_stock: Mapped[bool] = mapped_column(Boolean, default=True, server_default="true")

    product: Mapped[Product] = relationship(back_populates="prices")
    store: Mapped[Store] = relationship()

    __table_args__ = (
        UniqueConstraint("product_id", "store_id", "observed_on", name="uq_price_point_day"),
        CheckConstraint("price > 0", name="price_positive"),
        Index("ix_price_points_product_day", "product_id", "observed_on"),
    )
