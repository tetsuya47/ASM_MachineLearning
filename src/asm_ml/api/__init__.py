"""Optional FastAPI adapter. Importing this package loads no framework or data."""

from .app import API_ROUTES, create_app
from .runner import main as run_api

__all__ = ["API_ROUTES", "create_app", "run_api"]
