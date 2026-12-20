"""Exécution d'une suite Great Expectations (0.18, API fluent Spark) et mise à plat des résultats."""
import great_expectations as gx
from great_expectations.core import ExpectationSuite
from great_expectations.core.expectation_configuration import ExpectationConfiguration

try:   # barres de progression inutiles dans les logs
    from great_expectations.data_context.types.base import ProgressBarsConfig
except ImportError:  # pragma: no cover
    ProgressBarsConfig = None


def run_suite(df, table: str, expectations):
    """Valide `df` ; retourne une liste de dicts (un par expectation)."""
    ctx = gx.get_context(mode="ephemeral")
    if ProgressBarsConfig is not None:
        ctx.variables.progress_bars = ProgressBarsConfig(globally=False, metric_calculations=False, profilers=False)
    asset = ctx.sources.add_spark(f"spark_{table}").add_dataframe_asset(table)
    batch_request = asset.build_batch_request(dataframe=df)
    suite = ExpectationSuite(
        expectation_suite_name=f"{table}_suite",
        expectations=[ExpectationConfiguration(expectation_type=t, kwargs=kw, meta={"severity": sev})
                      for t, kw, sev in expectations])
    ctx.add_or_update_expectation_suite(expectation_suite=suite)
    validator = ctx.get_validator(batch_request=batch_request, expectation_suite_name=suite.expectation_suite_name)
    res = validator.validate(result_format={"result_format": "BASIC"})

    rows = []
    for r in res.results:
        cfg = r.expectation_config
        kw = cfg.kwargs
        col = kw.get("column") or ",".join(kw.get("column_list", [])) or \
            "/".join(str(kw[k]) for k in ("column_A", "column_B") if k in kw) or None
        raised = bool((r.exception_info or {}).get("raised_exception")) if isinstance(r.exception_info, dict) else False
        res_d = r.result or {}
        rows.append({
            "table_name": table, "expectation": cfg.expectation_type, "column": col,
            "severity": cfg.meta.get("severity", "error"),
            "success": bool(r.success) and not raised,
            "element_count": int(res_d.get("element_count") or 0),
            "unexpected_count": int(res_d.get("unexpected_count") or 0),
            "unexpected_percent": float(res_d.get("unexpected_percent") or 0.0),
            "observed_value": None if res_d.get("observed_value") is None else str(res_d.get("observed_value")),
            "raised_exception": raised,
        })
    return rows
