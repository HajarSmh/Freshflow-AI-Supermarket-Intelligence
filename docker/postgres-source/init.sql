-- Referentiel et stocks (source OLTP simulee, capte par Debezium)
CREATE SCHEMA IF NOT EXISTS retail;

CREATE TABLE retail.dim_store (
    store_id    INT PRIMARY KEY,
    city_id     INT,
    store_name  TEXT
);

CREATE TABLE retail.dim_product (
    product_id         INT PRIMARY KEY,
    product_name       TEXT,
    category           TEXT,
    shelf_life_days    INT,           -- duree de vie de reference (FoodKeeper)
    storage_temp_c     NUMERIC(4,1)   -- temperature cible de conservation
);

CREATE TABLE retail.lot (
    lot_id         BIGSERIAL PRIMARY KEY,
    product_id     INT NOT NULL REFERENCES retail.dim_product(product_id),
    store_id       INT NOT NULL REFERENCES retail.dim_store(store_id),
    received_date  DATE NOT NULL,
    expiry_date    DATE NOT NULL,     -- date de peremption (MHD)
    initial_qty    INT NOT NULL,
    remaining_qty  INT NOT NULL,
    unit_cost      NUMERIC(8,2),
    unit_price     NUMERIC(8,2),
    updated_at     TIMESTAMP DEFAULT now()
);

CREATE TABLE retail.stock_snapshot (
    snapshot_id    BIGSERIAL PRIMARY KEY,
    snapshot_date  DATE NOT NULL,
    product_id     INT NOT NULL,
    store_id       INT NOT NULL,
    stock_qty      INT NOT NULL
);

CREATE INDEX idx_lot_expiry ON retail.lot(expiry_date);
