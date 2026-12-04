"""Provider import direction and facade compatibility, without provider I/O."""

import ast
import importlib
from pathlib import Path
import sys

import pytest


@pytest.mark.parametrize("first", [
    "asm_ml.data.providers.contracts",
    "asm_ml.data.providers.vn_market_data_adapter",
    "asm_ml.data.providers.dnse_adapter",
    "asm_ml.data.providers",
])
def test_provider_modules_import_in_either_order_with_identical_public_contracts(monkeypatch, first):
    import asm_ml.data as parent

    prefix = "asm_ml.data.providers"
    original = {name: module for name, module in sys.modules.items()
                if name == prefix or name.startswith(prefix + ".")}
    previous_attribute = getattr(parent, "providers", None)
    try:
        for name in original:
            monkeypatch.delitem(sys.modules, name)
        importlib.import_module(first)
        facade = importlib.import_module(prefix)
        contracts = importlib.import_module(prefix + ".contracts")
        adapter = importlib.import_module(prefix + ".vn_market_data_adapter")
        dnse = importlib.import_module(prefix + ".dnse_adapter")
        for name in contracts.__all__:
            assert getattr(facade, name) is getattr(contracts, name)
            assert getattr(contracts, name).__module__ == prefix
        assert adapter.DailyMarketRequest is contracts.DailyMarketRequest
        assert adapter.ProviderStatus is contracts.ProviderStatus
        assert issubclass(dnse.DNSEDailyMarketProvider, contracts.MarketDataProvider)
        assert facade.create_controlled_daily_provider is adapter.create_controlled_daily_provider
        assert facade.create_vn_market_data_provider is adapter.create_vn_market_data_provider
    finally:
        for name in tuple(sys.modules):
            if name == prefix or name.startswith(prefix + "."):
                sys.modules.pop(name)
        sys.modules.update(original)
        if previous_attribute is None:
            vars(parent).pop("providers", None)
        else:
            parent.providers = previous_attribute


def test_provider_contracts_and_adapters_have_no_reverse_facade_dependency():
    directory = Path(__file__).parents[2] / "src" / "asm_ml" / "data" / "providers"
    for name in ("contracts.py", "vn_market_data_adapter.py", "dnse_adapter.py"):
        tree = ast.parse((directory / name).read_text(encoding="utf-8"))
        imports = [node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
        assert "asm_ml.data.providers" not in imports
        if name == "contracts.py":
            assert not any(module and "adapter" in module for module in imports)
        else:
            assert "asm_ml.data.providers.contracts" in imports
