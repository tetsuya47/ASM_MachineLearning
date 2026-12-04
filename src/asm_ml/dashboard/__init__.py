"""Offline dashboard presentation; Streamlit is imported only by its entry point."""

from asm_ml.dashboard.presentation import (
    DashboardView, MetadataPage, TableView, build_dashboard_view, evaluation_table, health_table, history_table,
    load_dashboard_page, load_dashboard_view, model_table, parse_prediction_as_of, prediction_result_table,
)

__all__ = [
    "DashboardView", "MetadataPage", "TableView", "build_dashboard_view", "evaluation_table", "health_table",
    "history_table", "load_dashboard_page", "load_dashboard_view", "model_table", "parse_prediction_as_of",
    "prediction_result_table",
]
