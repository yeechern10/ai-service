"""Single shared DeclarativeBase for the whole project.

Both the app-schema models and the read-only olist mappings subclass this, so
all tables live in one MetaData registry and cross-schema foreign keys
(e.g. app.demo_order_aliases -> olist.orders) resolve correctly.
"""

from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    pass
