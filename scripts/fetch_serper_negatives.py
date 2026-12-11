"""
Fetch real news headlines from Google News via Serper (serper.dev).

Real titles serve three purposes:
- style examples for generate_synthetic_negatives.py
- a real share of the training negatives
- a held-out real-only test set, to catch the classifier learning synthetic style

Plan entries are keyword searches pinned to a date window (spreads events across
2024-2026 instead of this week's news). Each page of results costs one Serper
credit and returns at most 10 articles; PAGES_PER_QUERY pages are read per entry.
Raw responses are cached in ../data/serper_raw/, so a re-run never spends a
credit twice.

The first training set was collected with SerpApi, including Google News topic
sections per edition (US, GB, IN, NG), which Serper does not offer. Those
responses stay cached in ../data/serpapi_raw/ and are still read when extracting
titles; entries already cached there are not fetched again.

Water-related titles are kept: verify_negatives.py decides which are safe
negatives (e.g. utility news) and which are water conflict.

Output:
- ../data/real_headlines.csv  (Headline, kind, entry, gl, source, date, link, water_terms)

Usage:
    python fetch_serper_negatives.py --dry-run     # print plan and credit cost, no API calls
    python fetch_serper_negatives.py --limit 2     # fetch the first 2 uncached entries
    python fetch_serper_negatives.py --match "ng gunmen"
    python fetch_serper_negatives.py               # run the full plan

Requirements:
    SERPER_API_KEY in ../.env, the repo root .env, or the environment
"""

import argparse
import csv
import json
import re
import time
import urllib.request
from datetime import date
from pathlib import Path

from negatives_common import (
    REAL_HEADLINES_PATH,
    SERPAPI_RAW_DIR,
    SERPER_RAW_DIR,
    WATER_TERMS,
    load_env_key,
    normalize,
)

NEWS_URL = "https://google.serper.dev/news"
PAGES_PER_QUERY = 3

# (query, gl, after, before)
DATED_QUERIES = [
    ("airstrike OR shelling", "us", "2024-02-01", "2024-04-01"),
    ("protest police clash", "gb", "2024-06-01", "2024-08-01"),
    ("gunmen attack", "ng", "2024-10-01", "2024-12-01"),
    ("election violence", "ke", "2025-01-01", "2025-03-01"),
    ("militants attack soldiers", "pk", "2025-04-01", "2025-06-01"),
    ("riot curfew", "in", "2025-07-01", "2025-09-01"),
    ("rebels seize town", "us", "2025-10-01", "2025-12-01"),
    ("water utility OR water supply", "za", "2024-03-01", "2024-06-01"),
    ("dam OR reservoir project", "in", "2025-02-01", "2025-05-01"),
    ("flood OR drought", "au", "2025-08-01", "2025-11-01"),
    ("kidnapped OR abducted", "ng", "2026-01-01", "2026-03-01"),
    ("coup OR mutiny", "us", "2026-03-01", "2026-05-01"),
    ("workers strike walkout", "za", "2026-05-01", "2026-07-01"),
    ("cartel OR gang shooting", "us", "2026-07-01", "2026-09-01"),
    ("election results", "in", "2024-04-01", "2024-07-01"),
    ("court sentenced OR jailed", "gb", "2024-08-01", "2024-10-01"),
    ("football OR cricket", "in", "2025-05-01", "2025-07-01"),
    ("inflation OR fuel prices", "ke", "2026-02-01", "2026-04-01"),
    ("hospital OR outbreak", "ph", "2024-11-01", "2025-01-01"),
    ("water treaty OR water agreement", "us", "2026-04-01", "2026-07-01"),
]

MIN_TITLE_CHARS = 30
MAX_TITLE_CHARS = 250


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def legacy_cache(query: str, gl: str, after: str, before: str) -> Path:
    """SerpApi cache file for a dated query (query text carried after:/before: operators)."""
    return SERPAPI_RAW_DIR / f"{gl}__{slug(f'{query} after:{after} before:{before}')}.json"


def serper_cache(query: str, gl: str, after: str, before: str) -> Path:
    return SERPER_RAW_DIR / f"{gl}__{slug(query)}__{after}__{before}.json"


def date_range_tbs(after: str, before: str) -> str:
    """Google custom date range, e.g. cdr:1,cd_min:2/1/2024,cd_max:4/1/2024."""
    a, b = date.fromisoformat(after), date.fromisoformat(before)
    return f"cdr:1,cd_min:{a.month}/{a.day}/{a.year},cd_max:{b.month}/{b.day}/{b.year}"


def search_news(api_key: str, q: str, gl: str, tbs: str, page: int) -> dict:
    body = json.dumps({"q": q, "gl": gl, "hl": "en", "tbs": tbs, "page": page}).encode()
    req = urllib.request.Request(
        NEWS_URL, data=body, method="POST",
        headers={"X-API-KEY": api_key, "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.load(resp)
    if "message" in data and "news" not in data:
        raise RuntimeError(data["message"])
    return data


def plan_steps() -> list[tuple[str, Path, dict]]:
    """(label, cache file, query params) for every planned entry, in order."""
    steps = []
    for query, gl, after, before in DATED_QUERIES:
        label = f"{gl} {query} {after}..{before}"
        legacy = legacy_cache(query, gl, after, before)
        path = legacy if legacy.exists() else serper_cache(query, gl, after, before)
        steps.append((label, path, {"q": query, "gl": gl, "tbs": date_range_tbs(after, before)}))
    return steps


def iter_articles(response: dict):
    """Yield (article, gl) from a Serper response or a cached SerpApi response."""
    if "news" in response:  # Serper, saved as {"searchParameters", "news": [all pages]}
        gl = response.get("searchParameters", {}).get("gl", "")
        for item in response["news"]:
            if item.get("title"):
                yield item, gl
        return
    gl = response.get("search_parameters", {}).get("gl", "")
    for item in response.get("news_results", []):  # SerpApi google_news
        if item.get("title"):
            yield item, gl
        for story in item.get("stories", []) or []:
            if story.get("title"):
                yield story, gl
        if (item.get("highlight") or {}).get("title"):
            yield item["highlight"], gl


def clean_title(title: str, source_name: str) -> str:
    title = re.sub(r"\s+", " ", title).strip()
    # Some titles carry a trailing " - Publisher" or " | Publisher"
    for sep in (" - ", " | ", " – "):
        if source_name and title.endswith(sep + source_name):
            title = title[: -len(sep + source_name)]
    return title


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="Print the plan and cache status, no API calls")
    parser.add_argument("--limit", type=int, default=None, help="Only fetch the first N uncached entries")
    parser.add_argument("--match", action="append", default=[], help="Only fetch entries whose label contains this (repeatable)")
    args = parser.parse_args()

    SERPER_RAW_DIR.mkdir(parents=True, exist_ok=True)
    steps = plan_steps()
    uncached = [s for s in steps if not s[1].exists()]
    pending = [s for s in uncached if not args.match or any(m in s[0] for m in args.match)]
    pending = pending[:args.limit] if args.limit is not None else pending

    print("=" * 80)
    print("Fetching Real Headlines from Google News (Serper)")
    print("=" * 80)
    print(f"\n  Plan: {len(steps)} entries ({len(steps) - len(uncached)} cached)")
    print(f"  To fetch this run: {len(pending)} entries, up to {len(pending) * PAGES_PER_QUERY} credits")

    if args.dry_run:
        for label, _, _ in pending:
            print(f"    {label}")
        return

    # ------------------------------------------------------------------------
    # 1. FETCH
    # ------------------------------------------------------------------------
    if pending:
        api_key = load_env_key("SERPER_API_KEY")
        print("\n[1/3] Fetching...")
        credits = 0
        for i, (label, path, params) in enumerate(pending, 1):
            news, first = [], None
            try:
                for page in range(1, PAGES_PER_QUERY + 1):
                    data = search_news(api_key, page=page, **params)
                    credits += data.get("credits", 1)
                    first = first or data
                    news.extend(data.get("news", []))
                    if len(data.get("news", [])) < 10:
                        break
                    time.sleep(0.3)
            except Exception as e:
                print(f"  ✗ {label}: {e}")
                continue
            path.write_text(json.dumps({"searchParameters": first["searchParameters"], "news": news}))
            print(f"  ✓ [{i}/{len(pending)}] {label}: {len(news)} articles")
        print(f"  ✓ {credits} Serper credits used")
    else:
        print("\n[1/3] All entries cached, no searches needed")

    # ------------------------------------------------------------------------
    # 2. EXTRACT TITLES
    # ------------------------------------------------------------------------
    print("\n[2/3] Extracting titles...")
    # Every cached response counts, including SerpApi topic sections and homepages
    sources = sorted(SERPAPI_RAW_DIR.glob("*.json")) + sorted(SERPER_RAW_DIR.glob("*.json"))
    seen = set()
    rows = []
    stats = {"total": 0, "length": 0, "duplicate": 0}
    for path in sources:
        name = path.stem
        kind = name.split("__")[0] if name.split("__")[0] in ("topic", "home") else "query"
        provider = "serpapi" if path.parent == SERPAPI_RAW_DIR else "serper"
        for art, gl in iter_articles(json.loads(path.read_text())):
            stats["total"] += 1
            source = art.get("source")
            source_name = source.get("name", "") if isinstance(source, dict) else (source or "")
            title = clean_title(art["title"], source_name)
            if not (MIN_TITLE_CHARS <= len(title) <= MAX_TITLE_CHARS):
                stats["length"] += 1
                continue
            key = normalize(title)
            if key in seen:
                stats["duplicate"] += 1
                continue
            seen.add(key)
            rows.append({
                "Headline": title,
                "kind": kind,
                "entry": f"{provider}:{name}",
                "gl": gl,
                "source": source_name,
                "date": art.get("iso_date") or art.get("date", ""),
                "link": art.get("link", ""),
                "water_terms": bool(WATER_TERMS.search(title)),
            })
    water = sum(1 for r in rows if r["water_terms"])
    print(f"  ✓ {stats['total']:,} articles seen; dropped {stats['length']:,} too short/long, "
          f"{stats['duplicate']:,} duplicates")
    print(f"  ✓ {len(rows):,} headlines kept ({water:,} with water terms)")

    # ------------------------------------------------------------------------
    # 3. SAVE
    # ------------------------------------------------------------------------
    print("\n[3/3] Saving...")
    with open(REAL_HEADLINES_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["Headline", "kind", "entry", "gl", "source", "date", "link", "water_terms"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"  ✓ {REAL_HEADLINES_PATH}")
    print("\n  Next: uv run verify_negatives.py ../data/real_headlines.csv")
    print("=" * 80)


if __name__ == "__main__":
    main()
