"""Actual Streamlit console entry point; no Streamlit import or I/O at import.

Run with the declared optional Streamlit dependency after it is installed by
the Owner. Session state retains one central ApplicationServices object and
its bounded request metadata. This page never connects directly to a model,
provider, registry, dataset or artifact, and has no training/upload controls.
"""

from asm_ml.core.errors import ContractError
from asm_ml.dashboard.presentation import (
    MetadataPage, TableView, health_table, load_dashboard_page, load_dashboard_view,
    parse_prediction_as_of, prediction_result_table,
)


def _show_table(st, table: TableView) -> None:
    if table.rows:
        st.dataframe(table.records(), hide_index=True, width="stretch")
    else:
        st.info(table.empty_message)


def _show_paged_metadata(st, services, section: str, label: str) -> MetadataPage | None:
    """Keep page controls bounded to current service counts on every rerun."""
    from asm_ml.application.errors import public_error

    try:
        controls = st.columns(2)
        with controls[0]:
            page_size = st.selectbox(f"{label} rows per page", (10, 25, 50, 100), index=2,
                                     key=f"asm_ml_{section}_page_size")
        first = load_dashboard_page(services, section, page_size=page_size)
        page_key = f"asm_ml_{section}_page_number"
        retained_page = st.session_state.get(page_key, 1)
        if type(retained_page) is not int or not 1 <= retained_page <= first.page_count:
            st.session_state[page_key] = 1
        with controls[1]:
            page_number = st.number_input(f"{label} page", min_value=1, max_value=first.page_count,
                                           value=1, step=1, key=page_key, disabled=first.page_count == 1)
        page = first if page_number == 1 else load_dashboard_page(
            services, section, page_number=page_number, page_size=page_size,
        )
        st.caption(f"Rows {page.first_row}–{page.last_row} of {page.total} · page {page.page_number} of {page.page_count}")
        _show_table(st, page.table)
        return page
    except Exception as exc:
        error = public_error(exc)["error"]
        st.error(f"{error['code']} · {error['message']}")
        return None


def main(services=None) -> None:
    """Render the real Streamlit page, importing its framework lazily."""
    try:
        import streamlit as st
    except ImportError:
        raise ContractError("DASHBOARD_DEPENDENCY_UNAVAILABLE", "The optional Streamlit runtime is not installed.") from None
    from asm_ml.application import create_application_services
    from asm_ml.application.errors import public_error

    st.set_page_config(page_title="ASM Daily · Offline Console", layout="wide", initial_sidebar_state="collapsed")
    st.title("ASM Daily · Offline Console")
    st.caption("Software checks and synthetic evidence. Production predictions remain blocked.")
    try:
        if services is None:
            if "asm_ml_application_services" not in st.session_state:
                st.session_state["asm_ml_application_services"] = create_application_services()
            services = st.session_state["asm_ml_application_services"]
        view = load_dashboard_view(services)
    except Exception as exc:
        error = public_error(exc)["error"]
        st.error(f"{error['code']} · {error['message']}")
        return
    for column, label, value in zip(st.columns(4), ("Runtime", "Data readiness", "Phase 1", "Provider selection"),
                                    (view.runtime_gate, view.data_readiness, view.phase_1, view.selected_provider)):
        column.metric(label, value)
    st.warning("BLOCKED — accepted data and approved production models are required for predictions.")
    overview_tab, model_tab, request_tab, history_tab, monitoring_tab = st.tabs((
        "Overview", "Models & evaluation", "Daily request", "Request history", "System status",
    ))
    with overview_tab:
        st.subheader("Governance and readiness")
        left, right = st.columns(2)
        with left:
            _show_table(st, view.governance)
        with right:
            _show_table(st, view.readiness)
        st.subheader("Universe · configuration")
        st.caption("Ten target stocks and six context indices. Prices and market charts require accepted data.")
        _show_table(st, view.universe)
        st.subheader("Provider status · metadata")
        _show_table(st, view.providers)
    with model_tab:
        st.subheader("Offline candidate catalog")
        st.info("All candidate runs and evaluation metrics shown here are synthetic software evidence. Registration does not approve production use.")
        _show_paged_metadata(st, services, "models", "Candidates")
        st.subheader("Evaluation reports · synthetic")
        _show_paged_metadata(st, services, "evaluations", "Evaluations")
    with request_tab:
        st.subheader("Daily prediction request")
        st.caption("Submit a request to inspect the current policy response. The Daily runtime is BLOCKED and produces no forecast.")
        with st.form("asm_daily_request", clear_on_submit=False):
            ticker = st.selectbox("Target stock", view.stocks)
            model_id = st.selectbox("Daily model", view.supported_model_ids)
            model_version = st.text_input("Model version", value="1.0.0", max_chars=16)
            run_id = st.text_input("Run ID", value="", max_chars=128)
            as_of = st.text_input("Prediction cutoff · ISO 8601 with timezone", value="", max_chars=64,
                                  placeholder="YYYY-MM-DDTHH:MM:SS+07:00")
            st.caption("Horizon: 1d · next supplied trading session")
            submitted = st.form_submit_button("Submit Daily request", disabled=not view.stocks or not view.supported_model_ids)
        if submitted:
            st.session_state.pop("asm_ml_last_request_result", None)
            try:
                cutoff = parse_prediction_as_of(as_of)
                st.session_state["asm_ml_last_request_result"] = services.predict_daily({
                    "ticker": ticker, "model_id": model_id, "model_version": model_version, "run_id": run_id,
                    "prediction_as_of": cutoff.isoformat(), "horizon": "1d",
                })
            except Exception as exc:
                error = public_error(exc)["error"]
                st.error(f"{error['code']} · {error['message']}")
        result = st.session_state.get("asm_ml_last_request_result")
        if result is not None:
            st.subheader("Latest request result")
            try:
                _show_table(st, prediction_result_table(result))
            except Exception as exc:
                error = public_error(exc)["error"]
                st.error(f"{error['code']} · {error['message']}")
    with history_tab:
        st.subheader("Session request history")
        st.caption("Browse requests retained by this application session. Current entries record blocked requests and contain no forecast probabilities.")
        page = _show_paged_metadata(st, services, "history", "Requests")
        if page is not None and page.table.rows:
            request_id = st.selectbox("Retained request details", tuple(row[0] for row in page.table.rows))
            try:
                with st.expander("Selected request details", expanded=False):
                    _show_table(st, prediction_result_table(services.prediction_metadata(request_id)))
            except Exception as exc:
                error = public_error(exc)["error"]
                st.error(f"{error['code']} · {error['message']}")
    with monitoring_tab:
        st.subheader("Application liveness")
        st.caption("Liveness reports whether the application responds. Data readiness and production model approval are separate controls.")
        try:
            _show_table(st, health_table(services.health()))
        except Exception as exc:
            error = public_error(exc)["error"]
            st.error(f"{error['code']} · {error['message']}")
        st.subheader("Data and production readiness")
        _show_table(st, view.readiness)
        st.info("Market prices, charts, news freshness and collector health are unavailable in this offline console.")


if __name__ == "__main__":
    main()
