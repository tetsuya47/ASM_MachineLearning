"""Filesystem-independent validation for daily market records."""

from .daily import ValidationPolicy, ValidationResult, validate_records

__all__ = ["ValidationPolicy", "ValidationResult", "validate_records"]
