# Olist Brazilian E-Commerce Dataset

Development/demo database for the AI customer service prototype.

- **Source:** [Brazilian E-Commerce Public Dataset by Olist (Kaggle)](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
- **Local copy:** `data/olist-brazilian-ecommerce/` (gitignored — download from Kaggle, do not commit)
- **Coverage:** ~100k anonymized orders, 2016–2018. **Historical sample data — not a live store backend.**
- **License/terms:** see the Kaggle dataset page; anonymized per Olist's release notes.

## Files loaded (9 CSVs, schema `olist`)

| CSV | Table | Rows (canonical) | Grain / join keys |
|---|---|---|---|
| olist_orders_dataset.csv | `orders` | 99,441 | `order_id` PK, `customer_id` FK |
| olist_order_items_dataset.csv | `order_items` | 112,650 | (`order_id`, `order_item_id`) PK, `product_id`, `seller_id` FKs |
| olist_order_payments_dataset.csv | `order_payments` | 103,886 | (`order_id`, `payment_sequential`) PK |
| olist_order_reviews_dataset.csv | `order_reviews` | 99,224 | `review_id` PK, `order_id` FK |
| olist_customers_dataset.csv | `customers` | 99,441 | `customer_id` PK — **never exposed via agent tools** |
| olist_products_dataset.csv | `products` | 32,951 | `product_id` PK |
| olist_sellers_dataset.csv | `sellers` | 3,095 | `seller_id` PK |
| product_category_name_translation.csv | `category_translation` | 71 | PT → EN category names (join for English answers) |
| olist_geolocation_dataset.csv | `geolocation` | ~1M | **skipped by default** (`--with-geolocation` to opt in) |

## Ingestion

```bash
uv run python scripts/ingest_olist.py            # load + validate row counts
uv run python scripts/ingest_olist.py --drop-existing   # reload from scratch
uv run python scripts/seed_demo.py               # seed ORD-1024 demo alias
```

Row counts are asserted during ingestion; a mismatch fails loudly. Raw field
names and values are preserved as released (including the `product_*_lenght`
column typo). Access rules: the app connects with a SELECT-only role on this
schema; `customers`/`geolocation` data is never returned by agent tools (PRD §8).
