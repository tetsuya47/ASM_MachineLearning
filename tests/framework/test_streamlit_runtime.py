"""Actual optional AppTest execution; absent Streamlit produces explicit skips.

No fake Streamlit object is used. A synthetic temporary config redirects global
and project configuration before the real package is imported. AppTest retains
its real script thread, with a socket-free, non-running stdlib loop for this
synchronous page. No HTTP server is launched and no isolation guard is weakened.
The package must be installed separately with Owner approval; these tests neither
install it nor substitute a runtime.
"""

import asyncio
import importlib.metadata
import importlib.util
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace

import pytest

from interface_test_helpers import _TimerOnlyLoop


def _widget(elements, label):
    return next(element for element in elements if element.label == label)


class _AppTestTemporaryDirectory(tempfile.TemporaryDirectory):
    """Own AppTest's unused script directory without recursive cleanup.

    These tests use from_file, so the import-time TMP_DIR must stay empty.
    Retain stdlib allocation/finalization, but fail closed if cleanup would
    need to discover children or remove a path this class did not allocate.
    """

    _owned_names = set()

    def __init__(self, *, directory):
        super().__init__(dir=directory, prefix="streamlit-apptest-")
        self._owned_names.add(self.name)

    @classmethod
    def _rmtree(cls, name, ignore_errors=False, repeated=False):
        if name not in cls._owned_names or ignore_errors or repeated:
            raise AssertionError("AppTest cleanup must target its owned empty directory.")
        Path(name).rmdir()
        cls._owned_names.remove(name)


def test_apptest_temporary_directory_is_removed_explicitly(tmp_path):
    directory = _AppTestTemporaryDirectory(directory=tmp_path)
    path = Path(directory.name)
    assert path.parent == tmp_path and path.is_dir()
    directory.cleanup()
    assert not path.exists() and not directory._finalizer.alive
    directory.cleanup()


def test_apptest_cleanup_refuses_nonempty_directory_without_discovery(tmp_path):
    directory = _AppTestTemporaryDirectory(directory=tmp_path)
    path = Path(directory.name)
    owned_file = path / "unexpected-script.py"
    owned_file.write_text("# synthetic only", encoding="utf-8")
    try:
        with pytest.raises(OSError):
            directory.cleanup()
        assert owned_file.read_text(encoding="utf-8") == "# synthetic only"
    finally:
        owned_file.unlink()
        directory.cleanup()
    assert not path.exists()


@pytest.fixture
def app_test(monkeypatch, tmp_path):
    # Pinned 1.68 config.get_config_options reads Path.home() and CWD config
    # before applying programmatic set_option overrides. Route both locations
    # to a synthetic file before import, without reassigning HOME or probing
    # actual user/project config, secrets, or credential files.
    config_directory = tmp_path / ".streamlit"
    config_directory.mkdir()
    (config_directory / "config.toml").write_text(
        '[secrets]\nfiles = []\n'
        '[server]\nfileWatcherType = "none"\nrunOnSave = false\n'
        'headless = true\nenableStaticServing = false\n'
        '[browser]\ngatherUsageStats = false\n'
        '[client]\nshowErrorDetails = "none"\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    for name in tuple(os.environ):
        if name.upper().startswith("STREAMLIT_"):
            monkeypatch.delenv(name)
    # The real package sets this harmless display option at import. Register
    # its temporary value with monkeypatch so fixture teardown restores it.
    monkeypatch.setenv("MPLBACKEND", "Agg")
    streamlit = pytest.importorskip("streamlit", minversion="1.68.0",
                                    reason="Optional Streamlit runtime is not installed; AppTest has not executed.",
                                    exc_type=ImportError)
    assert streamlit.__version__ == "1.68.0", "Bootstrap source review covers the exact pinned Streamlit runtime."
    from streamlit import config

    monkeypatch.setattr(config, "get_config_files", lambda filename: [str(config_directory / filename)])
    config.get_config_options(force_reparse=True)
    assert streamlit.get_option("secrets.files") == []
    assert streamlit.get_option("server.fileWatcherType") == "none"
    assert streamlit.get_option("browser.gatherUsageStats") is False
    assert streamlit.get_option("server.enableStaticServing") is False

    # AppTest 1.68 owns a loop but ScriptRunner merely installs it on its real
    # script thread. The dashboard has no async I/O. Keep Windows' default loop
    # from creating a wakeup socket; cross-thread/I/O scheduling still fails.
    monkeypatch.setattr(asyncio, "new_event_loop", _TimerOnlyLoop)

    # Native component discovery scans distribution metadata even when watchers
    # are disabled. Keep genuine discovery inside the installed runtime path,
    # rather than allowing importlib to enumerate repository entries in sys.path.
    runtime_packages = Path(streamlit.__file__).parent.parent
    assert runtime_packages.name == "site-packages"
    distributions = importlib.metadata.distributions
    from streamlit.components.v2 import manifest_scanner

    def scoped_distributions(**kwargs):
        kwargs.setdefault("path", [str(runtime_packages)])
        return distributions(**kwargs)

    # Only the scanner's import binding changes; the real stdlib metadata API,
    # distribution objects, component scanner and AppTest all still execute.
    scanner_metadata = SimpleNamespace(distributions=scoped_distributions,
                                       Distribution=importlib.metadata.Distribution)
    monkeypatch.setattr(manifest_scanner, "importlib", SimpleNamespace(
        metadata=scanner_metadata, util=importlib.util,
    ))
    # AppTest creates a process-global TemporaryDirectory during import, even
    # for from_file. Give the real stdlib resource an explicitly owned parent
    # and empty-directory cleanup, then release it before fixture teardown.
    # No recursive walk, finalizer suppression, or isolation-guard change is
    # needed. A future from_string call fails cleanup if it leaves any files.
    owned_directories = []

    def app_test_directory():
        directory = _AppTestTemporaryDirectory(directory=tmp_path)
        owned_directories.append(directory)
        return directory

    try:
        with monkeypatch.context() as temporary_patch:
            temporary_patch.setattr(tempfile, "TemporaryDirectory", app_test_directory)
            from streamlit.testing.v1 import AppTest
            from streamlit.testing.v1.app_test import TMP_DIR

        assert isinstance(TMP_DIR, _AppTestTemporaryDirectory)
        source = Path(__file__).parents[2] / "src" / "asm_ml" / "dashboard" / "streamlit_app.py"
        yield AppTest.from_file(str(source), default_timeout=10)
    finally:
        # Also release allocations if the real AppTest import/setup fails.
        for directory in owned_directories:
            directory.cleanup()
            assert not Path(directory.name).exists() and not directory._finalizer.alive


def test_real_streamlit_page_renders_blocked_metadata_and_native_sections(app_test):
    app = app_test.run()
    assert not app.exception
    assert app.title[0].value == "ASM Daily · Offline Console"
    assert [tab.label for tab in app.tabs] == [
        "Overview", "Models & evaluation", "Daily request", "Request history", "System status",
    ]
    assert any(metric.value == "BLOCKED" for metric in app.metric)
    assert len(_widget(app.selectbox, "Target stock").options) == 10
    assert len(_widget(app.selectbox, "Daily model").options) == 4
    assert all(element.value == 1 for element in app.number_input)
    assert not app.session_state["asm_ml_application_services"].prediction_history()["items"]


def test_real_streamlit_form_retains_blocked_request_without_probability(app_test):
    app = app_test.run()
    app.text_input[1].input("synthetic-dashboard-request")
    app.text_input[2].input("2026-01-01T09:00:00+00:00")
    app.button[0].click().run()
    assert not app.exception
    result = app.session_state["asm_ml_last_request_result"]
    assert result["status"] == "blocked" and result["runtime_gate"] == "BLOCKED"
    assert result["probability_up"] is None and result["prediction"] is None
    history = app.session_state["asm_ml_application_services"].prediction_history()["items"]
    assert len(history) == 1 and history[0]["prediction_id"] == result["prediction_id"]


def test_real_streamlit_invalid_cutoff_displays_safe_error_without_recording_request(app_test):
    app = app_test.run()
    app.text_input[1].input("synthetic-dashboard-request")
    app.text_input[2].input("2026-01-01T09:00:00")
    app.button[0].click().run()
    assert not app.exception
    assert any("INVALID_PREDICTION_AS_OF" in error.value for error in app.error)
    assert not app.session_state["asm_ml_application_services"].prediction_history()["items"]


def test_real_streamlit_history_paging_and_selected_request_details(app_test):
    from asm_ml.application import create_application_services

    services = create_application_services()
    created = []
    for index in range(53):
        created.append(services.predict_daily({
            "ticker": "VIC", "model_id": "asm_daily_knn", "model_version": "1.0.0",
            "run_id": f"synthetic-app-page-{index}", "prediction_as_of": "2026-01-01T09:00:00+00:00",
        }))
    app_test.session_state["asm_ml_application_services"] = services
    app = app_test.run()
    assert not app.exception
    _widget(app.number_input, "Requests page").set_value(2).run()
    assert not app.exception
    assert any(caption.value == "Rows 51–53 of 53 · page 2 of 2" for caption in app.caption)
    selected = _widget(app.selectbox, "Retained request details")
    assert len(selected.options) == 3 and selected.options[-1] == created[0]["prediction_id"]
    selected.select(created[0]["prediction_id"]).run()
    assert not app.exception
    tables = [dataframe.value for dataframe in app.dataframe]
    assert any("Current state" in table and "synthetic-app-page-0" in table["Current state"].tolist()
               for table in tables)


def test_real_streamlit_changed_page_size_clamps_obsolete_page_number(app_test):
    from asm_ml.application import create_application_services

    services = create_application_services()
    for index in range(11):
        services.predict_daily({
            "ticker": "VIC", "model_id": "asm_daily_knn", "model_version": "1.0.0",
            "run_id": f"synthetic-app-size-{index}", "prediction_as_of": "2026-01-01T09:00:00+00:00",
        })
    app_test.session_state["asm_ml_application_services"] = services
    app = app_test.run()
    _widget(app.selectbox, "Requests rows per page").select(10).run()
    _widget(app.number_input, "Requests page").set_value(2).run()
    assert not app.exception and app.session_state["asm_ml_history_page_number"] == 2
    _widget(app.selectbox, "Requests rows per page").select(50).run()
    assert not app.exception and app.session_state["asm_ml_history_page_number"] == 1
    assert any(caption.value == "Rows 1–11 of 11 · page 1 of 1" for caption in app.caption)
