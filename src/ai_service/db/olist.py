"""Read-only mappings of the raw Olist dataset tables (schema `olist`).

These mirror the CSV structure exactly — raw field names and values are kept
as-is per the PRD. The application connects with a role that has SELECT-only
privileges on this schema; nothing here may write.

PII note: `customers` (and the opt-in `geolocation`) exist for data fidelity
but must NEVER be exposed through agent tools (PRD section 8).
"""

from datetime import datetime

from sqlalchemy import BigInteger, DateTime, Float, ForeignKey, Integer, Numeric, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from ai_service.db.base import Base


class Order(Base):
    __tablename__ = "orders"
    order_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    customer_id: Mapped[str] = mapped_column(String(32), nullable=False)
    order_status: Mapped[str] = mapped_column(String(16), nullable=False)
    order_purchase_timestamp: Mapped[datetime | None] = mapped_column(DateTime)
    order_approved_at: Mapped[datetime | None] = mapped_column(DateTime)
    order_delivered_carrier_date: Mapped[datetime | None] = mapped_column(DateTime)
    order_delivered_customer_date: Mapped[datetime | None] = mapped_column(DateTime)
    order_estimated_delivery_date: Mapped[datetime | None] = mapped_column(DateTime)
    __table_args__ = {"schema": "olist"}


class OrderItem(Base):
    __tablename__ = "order_items"
    order_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("olist.orders.order_id"), primary_key=True
    )
    order_item_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    product_id: Mapped[str] = mapped_column(String(32), nullable=False)
    seller_id: Mapped[str] = mapped_column(String(32), nullable=False)
    shipping_limit_date: Mapped[datetime | None] = mapped_column(DateTime)
    price: Mapped[float | None] = mapped_column(Numeric(12, 2))
    freight_value: Mapped[float | None] = mapped_column(Numeric(12, 2))
    __table_args__ = {"schema": "olist"}


class OrderPayment(Base):
    __tablename__ = "order_payments"
    order_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("olist.orders.order_id"), primary_key=True
    )
    payment_sequential: Mapped[int] = mapped_column(Integer, primary_key=True)
    payment_type: Mapped[str | None] = mapped_column(String(32))
    payment_installments: Mapped[int | None] = mapped_column(Integer)
    payment_value: Mapped[float | None] = mapped_column(Numeric(12, 2))
    __table_args__ = {"schema": "olist"}


class OrderReview(Base):
    __tablename__ = "order_reviews"
    # The raw CSV contains duplicate review_ids, so a surrogate PK keeps raw data verbatim.
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    review_id: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    order_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("olist.orders.order_id"), nullable=False, index=True
    )
    review_score: Mapped[int | None] = mapped_column(Integer)
    review_comment_title: Mapped[str | None] = mapped_column(Text)
    review_comment_message: Mapped[str | None] = mapped_column(Text)
    review_creation_date: Mapped[datetime | None] = mapped_column(DateTime)
    review_answer_timestamp: Mapped[datetime | None] = mapped_column(DateTime)
    __table_args__ = {"schema": "olist"}


class Customer(Base):
    """Exists for data fidelity only — never expose through agent tools."""

    __tablename__ = "customers"
    customer_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    customer_unique_id: Mapped[str | None] = mapped_column(String(32))
    customer_zip_code_prefix: Mapped[str | None] = mapped_column(String(8))
    customer_city: Mapped[str | None] = mapped_column(String(64))
    customer_state: Mapped[str | None] = mapped_column(String(8))
    __table_args__ = {"schema": "olist"}


class Product(Base):
    __tablename__ = "products"
    product_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    product_category_name: Mapped[str | None] = mapped_column(String(128))
    product_name_lenght: Mapped[float | None] = mapped_column(Float)  # sic — raw CSV column
    product_description_lenght: Mapped[float | None] = mapped_column(Float)  # sic
    product_photos_qty: Mapped[float | None] = mapped_column(Float)
    product_weight_g: Mapped[float | None] = mapped_column(Float)
    product_length_cm: Mapped[float | None] = mapped_column(Float)
    product_height_cm: Mapped[float | None] = mapped_column(Float)
    product_width_cm: Mapped[float | None] = mapped_column(Float)
    __table_args__ = {"schema": "olist"}


class Seller(Base):
    __tablename__ = "sellers"
    seller_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    seller_zip_code_prefix: Mapped[str | None] = mapped_column(String(8))
    seller_city: Mapped[str | None] = mapped_column(String(64))
    seller_state: Mapped[str | None] = mapped_column(String(8))
    __table_args__ = {"schema": "olist"}


class CategoryTranslation(Base):
    __tablename__ = "category_translation"
    product_category_name: Mapped[str] = mapped_column(String(128), primary_key=True)
    product_category_name_english: Mapped[str | None] = mapped_column(String(128))
    __table_args__ = {"schema": "olist"}


class Geolocation(Base):
    """~1M rows. Skipped by default during ingestion (`--with-geolocation` to opt in)."""

    __tablename__ = "geolocation"
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    geolocation_zip_code_prefix: Mapped[str | None] = mapped_column(String(8))
    geolocation_lat: Mapped[float | None] = mapped_column(Float)
    geolocation_lng: Mapped[float | None] = mapped_column(Float)
    geolocation_city: Mapped[str | None] = mapped_column(String(64))
    geolocation_state: Mapped[str | None] = mapped_column(String(8))
    __table_args__ = {"schema": "olist"}
