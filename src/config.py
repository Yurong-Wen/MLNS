"""Project configuration for sector contagion analysis."""

from __future__ import annotations

SECTOR_TICKERS = {
    "Technology": ["AAPL", "MSFT", "NVDA", "AVGO", "ORCL", "CRM", "ADBE", "CSCO"],
    "Financials": ["JPM", "BAC", "WFC", "GS", "MS", "C", "BLK", "SCHW"],
    "Energy": ["XOM", "CVX", "COP", "EOG", "SLB", "MPC", "VLO", "PSX"],
    "Healthcare": ["JNJ", "PFE", "MRK", "ABBV", "LLY", "TMO", "DHR", "BMY"],
    "Industrials": ["CAT", "HON", "UNP", "RTX", "BA", "DE", "ETN", "GE"],
    "Consumer": ["AMZN", "WMT", "COST", "HD", "MCD", "NKE", "SBUX", "TGT"],
}

DEFAULT_START_DATE = "2018-01-01"
DEFAULT_END_DATE = "2025-12-31"
DEFAULT_ROLLING_WINDOW = 45
DEFAULT_HORIZON = 5


def ticker_to_sector() -> dict[str, str]:
    """Return a lookup mapping from ticker to sector."""
    out: dict[str, str] = {}
    for sector, tickers in SECTOR_TICKERS.items():
        for ticker in tickers:
            out[ticker] = sector
    return out
