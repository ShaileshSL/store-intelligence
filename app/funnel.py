"""
funnel.py — re-exports get_store_funnel from metrics for clean module layout.
The funnel logic lives in metrics.py alongside other store-level aggregations.
"""
from metrics import get_store_funnel  # noqa: F401
