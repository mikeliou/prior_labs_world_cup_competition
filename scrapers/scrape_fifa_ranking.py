"""Fetch the FIFA/Coca-Cola world ranking into a CSV.

The public rankings page (https://www.fifa.com/en/world-rankings) is a
client-side React app that loads its data from FIFA's JSON API:

    https://api.fifa.com/api/v3/fifarankings/rankings/live

So we call that endpoint directly -- no HTML scraping required. The endpoint
returns the live ranking (the same values shown on the site between official
releases). Use `gender=1` for men and `gender=2` for women.

Required dependencies (install manually):
    pip install requests

Usage:
    python scrape_fifa_ranking.py
    python scrape_fifa_ranking.py --gender 2 --out women.csv
"""
from __future__ import annotations

import argparse
import csv
import logging
import os
import sys
from datetime import date

import requests

logging.basicConfig(
    format="[%(levelname)s] %(asctime)s - %(name)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger("fifa_ranking")

API_URL = "https://api.fifa.com/api/v3/fifarankings/rankings/live"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json",
    "Accept-Language": "en-US,en;q=0.9",
}


def _team_name(team_name: object) -> str:
    """Pull the English description out of FIFA's localized name list."""
    if isinstance(team_name, list):
        for entry in team_name:
            if isinstance(entry, dict) and entry.get("Description"):
                return str(entry["Description"])
    return ""


def parse_results(results: list[dict]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for entry in results:
        rows.append(
            {
                "rank": entry.get("Rank"),
                "country": _team_name(entry.get("TeamName")),
                "country_code": entry.get("IdCountry"),
                "confederation": entry.get("ConfederationName"),
                "points": entry.get("TotalPoints"),
            }
        )
    return rows


def scrape(gender: int, timeout: int) -> list[dict[str, object]]:
    params = {"gender": gender, "sportType": 0, "language": "en"}
    logger.info(">>> Fetching FIFA ranking (gender=%d) ...", gender)
    try:
        resp = requests.get(
            API_URL, params=params, headers=HEADERS, timeout=timeout
        )
        resp.raise_for_status()
        payload = resp.json()
    except requests.RequestException as e:
        raise RuntimeError(f"Failed to fetch FIFA ranking API: {e}") from e
    except ValueError as e:
        raise RuntimeError(f"FIFA API returned non-JSON response: {e}") from e

    results = payload.get("Results")
    if not results:
        raise RuntimeError(
            "FIFA API returned no 'Results'; the schema may have changed."
        )

    rows = parse_results(results)
    rows.sort(key=lambda r: (r["rank"] is None, r["rank"]))
    logger.info("    Parsed %d ranked teams.", len(rows))
    return rows


def write_csv(rows: list[dict[str, object]], path: str) -> None:
    fieldnames = [
        "rank",
        "country",
        "country_code",
        "confederation",
        "points",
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
            os.path.join("data", f"fifa_world_ranking_{date.today():%Y%m%d}.csv"),
        ),
        help="Output CSV path.",
    )
    parser.add_argument(
        "--gender",
        type=int,
        default=int(os.getenv("GENDER", "1")),
        choices=(1, 2),
        help="1 = men, 2 = women.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=int(os.getenv("REQUEST_TIMEOUT", "30")),
        help="Per-request timeout in seconds.",
    )
    args = parser.parse_args()

    rows = scrape(args.gender, args.timeout)
    write_csv(rows, args.out)
    logger.info("=== Wrote %d teams to %s", len(rows), args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
