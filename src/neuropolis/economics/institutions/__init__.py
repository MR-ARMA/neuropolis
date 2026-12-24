"""Pluggable fiscal, legal, and banking institutions."""

from __future__ import annotations

from neuropolis.economics.institutions.noop import NoOpInstitution
from neuropolis.economics.institutions.sales_tax import SalesTaxInstitution

__all__ = ["NoOpInstitution", "SalesTaxInstitution"]
