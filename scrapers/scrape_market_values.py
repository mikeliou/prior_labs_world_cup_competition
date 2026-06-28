"""Scrape national-team market values from Transfermarkt into a CSV.

Source:
    https://www.transfermarkt.com/marktwertetop/wertvollstenationalmannschaften

Transfermarkt paginates the ranking 25 rows per page via the `?page=N`
query parameter. We walk pages until a page returns no rows (or
`--max-pages` is hit).

Required dependencies (install manually):
    pip install requests beautifulsoup4 lxml

Usage:
    python scrape_market_values.py
    python scrape_market_values.py --out my_values.csv --max-pages 4
"""
from __future__ import annotations

import argparse
import csv
import logging
import os
import re
import sys
import time
from datetime import date

import requests
from bs4 import BeautifulSoup

logging.basicConfig(
    format="[%(levelname)s] %(asctime)s - %(name)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger("market_values")

BASE_URL = (
    "https://www.transfermarkt.com/marktwertetop/wertvollstenationalmannschaften"
)

# Transfermarkt blocks default user agents; a browser-like header is required.
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}

_MULTIPLIERS = {"bn": 1_000_000_000, "m": 1_000_000, "k": 1_000, "th.": 1_000}
_VALUE_RE = re.compile(r"([\d.,]+)\s*(bn|m|k|th\.)?", re.IGNORECASE)


def parse_market_value(raw: str) -> int | None:
    """Convert a Transfermarkt value string (e.g. '€1.52bn') to whole euros.

    Returns None for empty/placeholder values such as '-'.
    """
    text = raw.replace("\xa0", " ").replace("€", "").strip()
    if not text or text in {"-", "?"}:
        return None

    match = _VALUE_RE.search(text)
    if not match:
        return None

    number, suffix = match.groups()
    # Transfermarkt uses '.' as the decimal separator and ',' as thousands.
    number = number.replace(",", "")
    multiplier = _MULTIPLIERS.get(suffix.lower(), 1) if suffix else 1
    return int(round(float(number) * multiplier))


def _cell_text(cell) -> str:
    return cell.get_text(strip=True) if cell else ""


def parse_page(html: str) -> list[dict[str, object]]:
    """Extract market-value rows from a single ranking page."""
    soup = BeautifulSoup(html, "lxml")
    table = soup.select_one("table.items")
    if table is None:
        return []

    rows: list[dict[str, object]] = []
    for tr in table.select("tbody > tr"):
        cells = tr.find_all("td", recursive=False)
        if len(cells) < 3:
            continue

        rank_text = _cell_text(cells[0])
        if not rank_text.isdigit():
            continue

        # Country name: prefer the flag image title, fall back to the link cell.
        name = ""
        flag = tr.select_one("img.flaggenrahmen, img[title]")
        if flag and flag.get("title"):
            name = flag["title"].strip()
        if not name:
            link = tr.select_one("td.hauptlink a, a.spielprofil_tooltip")
            name = _cell_text(link) if link else ""
        if not name:
            continue

        confed = _cell_text(cells[-2]) if len(cells) >= 4 else ""
        raw_value = _cell_text(cells[-1])

        rows.append(
            {
                "rank": int(rank_text),
                "country": name,
                "confederation": confed,
                "market_value_raw": raw_value,
                "market_value_eur": parse_market_value(raw_value),
            }
        )

    return rows


def scrape(max_pages: int, delay: float, timeout: int) -> list[dict[str, object]]:
    """Walk paginated rankings, returning all parsed rows."""
    session = requests.Session()
    session.headers.update(HEADERS)

    all_rows: list[dict[str, object]] = []
    seen_countries: set[str] = set()

    for page in range(1, max_pages + 1):
        params = {"page": page} if page > 1 else {}
        logger.info(">>> Fetching page %d ...", page)
        try:
            resp = session.get(BASE_URL, params=params, timeout=timeout)
            resp.raise_for_status()
        except requests.RequestException as e:
            raise RuntimeError(f"Failed to fetch page {page}: {e}") from e

        rows = parse_page(resp.text)
        if not rows:
            logger.info("--- Page %d returned no rows; stopping.", page)
            break

        # Pagination beyond the last page repeats the final page on Transfermarkt.
        new_rows = [r for r in rows if r["country"] not in seen_countries]
        if not new_rows:
            logger.info("--- Page %d had no new countries; stopping.", page)
            break

        for row in new_rows:
            seen_countries.add(row["country"])
        all_rows.extend(new_rows)
        logger.info("    Parsed %d rows (total %d).", len(new_rows), len(all_rows))

        time.sleep(delay)

    return all_rows


def write_csv(rows: list[dict[str, object]], path: str) -> None:
    fieldnames = [
        "rank",
        "country",
        "confederation",
        "market_value_raw",
        "market_value_eur",
    ]
    if os.path.dirname(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        default=os.getenv(
            "OUT_CSV",
            os.path.join("data", f"national_team_market_values_{date.today():%Y%m%d}.csv"),
        ),
        help="Output CSV path.",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=int(os.getenv("MAX_PAGES", "10")),
        help="Maximum ranking pages to fetch (25 rows each).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=float(os.getenv("REQUEST_DELAY", "1.5")),
        help="Seconds to wait between requests (be polite).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=int(os.getenv("REQUEST_TIMEOUT", "30")),
        help="Per-request timeout in seconds.",
    )
    args = parser.parse_args()

    rows = scrape(args.max_pages, args.delay, args.timeout)
    if not rows:
        logger.error("No rows scraped; the page layout may have changed.")
        return 1

    write_csv(rows, args.out)
    logger.info("=== Wrote %d teams to %s", len(rows), args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
