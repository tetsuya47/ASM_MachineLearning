"""Reviewable source contracts for the optional, framework-backed HTTP adapter."""

import ast
from pathlib import Path

from asm_ml.api import API_ROUTES


_API_SOURCE = Path(__file__).parents[2] / "src" / "asm_ml" / "api"


def test_undefined_classification_ratios_remain_nullable_at_the_public_boundary():
    tree = ast.parse((_API_SOURCE / "schemas.py").read_text(encoding="utf-8-sig"))
    metrics = next(node for node in ast.walk(tree) if isinstance(node, ast.ClassDef) and node.name == "MetricsMetadata")
    annotations = {node.target.id: ast.unparse(node.annotation) for node in metrics.body if isinstance(node, ast.AnnAssign)}
    assert all(annotations[field] == "float | None" for field in ("precision", "recall", "f1"))


def test_exact_approved_endpoint_families_exclude_administration_and_live_collection():
    assert {(method, path) for method, path, _, _ in API_ROUTES} == {
        ("GET", "/api/v1/health"), ("GET", "/api/v1/project/status"),
        ("GET", "/api/v1/data-readiness"), ("GET", "/api/v1/providers"),
        ("GET", "/api/v1/stocks"), ("GET", "/api/v1/models"),
        ("GET", "/api/v1/stocks/{ticker}"), ("GET", "/api/v1/models/{registration_id}"),
        ("GET", "/api/v1/metrics"),
        ("GET", "/api/v1/evaluations"), ("GET", "/api/v1/predictions/history"),
        ("GET", "/api/v1/predictions/{prediction_id}"),
        ("POST", "/api/v1/predictions"), ("POST", "/api/v1/predictions/batch"),
    }


def test_history_route_is_registered_before_the_dynamic_prediction_identifier():
    paths = [path for _, path, _, _ in API_ROUTES]
    assert paths.index("/api/v1/predictions/history") < paths.index("/api/v1/predictions/{prediction_id}")


def test_optional_framework_imports_are_deferred_until_explicit_factories():
    for filename in ("__init__.py", "app.py", "schemas.py"):
        tree = ast.parse((_API_SOURCE / filename).read_text(encoding="utf-8-sig"))
        imports = [node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))]
        modules = [node.module or "" for node in imports if isinstance(node, ast.ImportFrom)]
        modules.extend(alias.name for node in imports if isinstance(node, ast.Import) for alias in node.names)
        assert not any(module.split(".")[0] in {"fastapi", "pydantic", "starlette", "uvicorn"} for module in modules)
        assert not any(isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) for node in tree.body)


def test_request_contract_contains_only_supported_identifiers_and_cutoff():
    tree = ast.parse((_API_SOURCE / "schemas.py").read_text(encoding="utf-8-sig"))
    request = next(node for node in ast.walk(tree) if isinstance(node, ast.ClassDef) and node.name == "PredictionRequest")
    fields = {node.target.id for node in request.body if isinstance(node, ast.AnnAssign)}
    assert fields == {"ticker", "model_id", "model_version", "run_id", "prediction_as_of", "horizon",
                      "dataset_ref", "snapshot_ref", "lineage_ref"}


def test_adapter_uses_central_async_service_without_direct_model_or_provider_dependencies():
    tree = ast.parse((_API_SOURCE / "app.py").read_text(encoding="utf-8-sig"))
    modules = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    assert "asm_ml.application" in modules
    assert not any(module and module.startswith(("asm_ml.data.providers", "asm_ml.forecasting.training", "asm_ml.serving"))
                   for module in modules)
    registrations = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                     and isinstance(node.func, ast.Attribute) and node.func.attr == "add_api_route"]
    assert registrations and all("response_model" in {keyword.arg for keyword in node.keywords} for node in registrations)
