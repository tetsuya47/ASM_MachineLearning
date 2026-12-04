"""Standalone StockInsight package; configuration is local to this folder."""
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).absolute().parent / ".env")
