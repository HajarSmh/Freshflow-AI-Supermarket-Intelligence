"""Règles de qualité par table Silver : (type d'expectation GE, paramètres, sévérité).
sévérité "error" : fait échouer le job ; "warn" : consignée dans silver/_dq_results sans bloquer."""
E, W = "error", "warn"


def _nn(cols, sev=E):
    return [("expect_column_values_to_not_be_null", {"column": c}, sev) for c in cols]


SUITES = {
    "sales_daily": [
        ("expect_table_row_count_to_be_between", {"min_value": 1}, E),
        *_nn(["store_id", "product_id", "dt", "sale_amount", "discount", "stock_hour6_22_cnt"]),
        ("expect_compound_columns_to_be_unique", {"column_list": ["store_id", "product_id", "dt"]}, E),
        ("expect_column_values_to_be_between", {"column": "stock_hour6_22_cnt", "min_value": 0, "max_value": 16}, E),
        ("expect_column_values_to_be_between", {"column": "discount", "min_value": 0, "max_value": 1}, E),
        ("expect_column_values_to_be_in_set", {"column": "holiday_flag", "value_set": [0, 1]}, E),
        ("expect_column_values_to_be_in_set", {"column": "activity_flag", "value_set": [0, 1]}, E),
        ("expect_column_values_to_be_between", {"column": "sale_amount", "min_value": 0, "max_value": 100, "mostly": 0.9999}, W),
        ("expect_column_values_to_be_between", {"column": "avg_temperature", "min_value": -30, "max_value": 50, "mostly": 0.999}, W),
        ("expect_column_values_to_be_in_set", {"column": "is_discount_special", "value_set": [False], "mostly": 0.99}, W),
        ("expect_column_mean_to_be_between", {"column": "sale_amount", "min_value": 0.8, "max_value": 1.2}, W),
    ],
    "sales_events": [
        ("expect_table_row_count_to_be_between", {"min_value": 1}, E),
        *_nn(["event_id", "store_id", "product_id", "event_ts"]),
        ("expect_column_values_to_be_unique", {"column": "event_id"}, E),
        ("expect_column_values_to_be_between", {"column": "quantity", "min_value": 0, "strict_min": True, "max_value": 1000}, E),
        ("expect_column_values_to_be_between", {"column": "discount", "min_value": 0, "max_value": 1}, E),
    ],
    "sensor_readings": [
        ("expect_table_row_count_to_be_between", {"min_value": 1}, E),
        *_nn(["sensor_id", "event_ts", "temperature_c"]),
        ("expect_compound_columns_to_be_unique", {"column_list": ["sensor_id", "event_ts"]}, E),
        ("expect_column_values_to_be_between", {"column": "temperature_c", "min_value": -40, "max_value": 60}, E),
        ("expect_column_values_to_be_between", {"column": "temperature_c", "min_value": -5, "max_value": 15, "mostly": 0.95}, W),
    ],
    "lot_current": [
        ("expect_table_row_count_to_be_between", {"min_value": 1}, E),
        *_nn(["lot_id", "product_id", "store_id", "received_date", "expiry_date", "initial_qty", "remaining_qty"]),
        ("expect_column_values_to_be_unique", {"column": "lot_id"}, E),
        ("expect_column_values_to_be_between", {"column": "remaining_qty", "min_value": 0}, E),
        ("expect_column_pair_values_a_to_be_greater_than_b", {"column_A": "initial_qty", "column_B": "remaining_qty", "or_equal": True}, E),
        ("expect_column_pair_values_a_to_be_greater_than_b", {"column_A": "expiry_date", "column_B": "received_date", "or_equal": True}, E),
        ("expect_column_pair_values_a_to_be_greater_than_b", {"column_A": "unit_price", "column_B": "unit_cost", "or_equal": False}, W),
    ],
    "write_off": [
        *_nn(["write_off_id", "lot_id", "written_off_date"]),
        ("expect_column_values_to_be_unique", {"column": "write_off_id"}, E),
        ("expect_column_values_to_be_between", {"column": "qty", "min_value": 0, "strict_min": True}, E),
    ],
    "stock_snapshot": [
        *_nn(["snapshot_id", "snapshot_date", "product_id", "store_id"]),
        ("expect_column_values_to_be_unique", {"column": "snapshot_id"}, E),
        ("expect_column_values_to_be_between", {"column": "stock_qty", "min_value": 0}, E),
    ],
    "dim_store": [("expect_column_values_to_be_unique", {"column": "store_id"}, E), *_nn(["store_id"])],
    "dim_product": [
        ("expect_column_values_to_be_unique", {"column": "product_id"}, E), *_nn(["product_id"]),
        ("expect_column_values_to_be_between", {"column": "shelf_life_days", "min_value": 1, "max_value": 365}, E),
    ],
}

SUITES.update({
    "lot_ledger": [
        ("expect_table_row_count_to_be_between", {"min_value": 1}, E),
        *_nn(["lot_id", "store_id", "product_id", "received_date", "expiry_date", "initial_qty"]),
        ("expect_column_values_to_be_unique", {"column": "lot_id"}, E),
        ("expect_column_values_to_be_in_set", {"column": "status", "value_set": ["sold_out", "expired_waste", "open"]}, E),
        ("expect_column_pair_values_a_to_be_greater_than_b", {"column_A": "expiry_date", "column_B": "received_date", "or_equal": True}, E),
        ("expect_column_pair_values_a_to_be_greater_than_b", {"column_A": "unit_price", "column_B": "unit_cost", "or_equal": False}, W),
    ],
    "stock_daily": [
        ("expect_table_row_count_to_be_between", {"min_value": 1}, E),
        *_nn(["store_id", "product_id", "date"]),
        ("expect_compound_columns_to_be_unique", {"column_list": ["store_id", "product_id", "date"]}, E),
        ("expect_column_values_to_be_between", {"column": "close_stock", "min_value": 0}, E),
    ],
    "lot_daily": [
        *_nn(["lot_id", "date", "remaining_qty"]),
        ("expect_compound_columns_to_be_unique", {"column_list": ["lot_id", "date"]}, E),
        ("expect_column_values_to_be_between", {"column": "remaining_qty", "min_value": 0}, E),
    ],
    # ---------------------------------------------------------------- Gold
    "sales_cube": [
        ("expect_table_row_count_to_be_between", {"min_value": 1}, E),
        *_nn(["store_id", "product_id", "dt", "sale_amount"]),
        ("expect_compound_columns_to_be_unique", {"column_list": ["store_id", "product_id", "dt"]}, E),
        ("expect_column_values_to_be_between", {"column": "dow", "min_value": 1, "max_value": 7}, E),
    ],
    "sales_cube_agg": [
        ("expect_table_row_count_to_be_between", {"min_value": 1}, E),
        ("expect_column_values_to_be_between", {"column": "grouping_id", "min_value": 0, "max_value": 7}, E),
        ("expect_column_values_to_be_between", {"column": "stockout_rate", "min_value": 0, "max_value": 1}, E),
    ],
    "features_demand": [
        ("expect_table_row_count_to_be_between", {"min_value": 1}, E),
        *_nn(["store_id", "product_id", "origin_dt", "target_dt", "horizon", "y", "lag_0", "lag_1", "lag_6", "lag_13",
              "roll_mean_7", "roll_mean_14", "sample_weight", "split"]),
        ("expect_compound_columns_to_be_unique", {"column_list": ["store_id", "product_id", "target_dt", "horizon"]}, E),
        ("expect_column_values_to_be_in_set", {"column": "horizon", "value_set": [1, 7]}, E),
        ("expect_column_values_to_be_in_set", {"column": "split", "value_set": ["train", "val", "test"]}, E),
        ("expect_column_values_to_be_between", {"column": "sample_weight", "min_value": 0, "max_value": 1}, E),
        ("expect_column_values_to_be_between", {"column": "y", "min_value": 0}, E),
        ("expect_column_pair_values_a_to_be_greater_than_b", {"column_A": "target_dt", "column_B": "origin_dt", "or_equal": False}, E),
        ("expect_column_mean_to_be_between", {"column": "sample_weight", "min_value": 0.5, "max_value": 1.0}, W),
    ],
    "lot_risk": [
        ("expect_table_row_count_to_be_between", {"min_value": 1}, E),
        *_nn(["lot_id", "date", "days_to_expiry", "remaining_qty", "label", "split"]),
        ("expect_compound_columns_to_be_unique", {"column_list": ["lot_id", "date"]}, E),
        ("expect_column_values_to_be_in_set", {"column": "label", "value_set": [0, 1]}, E),
        ("expect_column_values_to_be_between", {"column": "days_to_expiry", "min_value": 1}, E),
        ("expect_column_values_to_be_between", {"column": "remaining_qty", "min_value": 1}, E),
        ("expect_column_mean_to_be_between", {"column": "label", "min_value": 0.001, "max_value": 0.5}, W),
    ],
    "lot_state_reconciliation": [
        ("expect_table_row_count_to_be_between", {"min_value": 1}, E),
        ("expect_column_values_to_be_in_set", {"column": "match", "value_set": [True], "mostly": 0.999}, W),
    ],
})
