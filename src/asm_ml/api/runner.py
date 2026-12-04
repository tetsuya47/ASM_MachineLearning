"""Explicit localhost runner for the optional FastAPI interface.

The application remains a factory so imports never start a listener. This
module is only used by the ``asm-ml-api`` console script or an explicit
``python -m`` invocation after the API extra is installed.
"""

from asm_ml.core.errors import ContractError


def main() -> None:
    """Start the API on localhost with the blocked offline service boundary."""
    try:
        import uvicorn
    except ImportError:
        raise ContractError("DEPENDENCY_UNAVAILABLE", "The optional Uvicorn runtime is not installed.") from None
    from .app import create_app

    uvicorn.run(create_app(), host="127.0.0.1", port=8000, log_level="info")


if __name__ == "__main__":
    main()


__all__ = ["main"]
