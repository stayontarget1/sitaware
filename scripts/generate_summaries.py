#!/usr/bin/env python3
"""Fetch the Monrovia and SGV feeds and flag which headlines are actually local.

The page hides headlines flagged false. LA County has no AI filter (keywords only),
so it isn't fetched here. The output file keeps its old name, summaries.json.
"""

import json
import os
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen, Request

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
MODEL = "claude-haiku-4-5-20251001"
SUMMARIES_FILE = Path(__file__).resolve().parent.parent / "summaries.json"
MAX_FEED_BYTES = 2 * 1024 * 1024  # 2 MB cap per feed

# Keep these feed lists in step with loadMonrovia() / loadSgv() in index.html.
COLUMNS = {
    "monrovia": {
        "label": "Monrovia",
        "feeds": [
            {"name": "Monrovia Now", "url": "https://www.monrovianow.com/feeds/posts/default?alt=rss"},
            {"name": "Google News", "url": "https://news.google.com/rss/search?q=%22Monrovia%22+%22California%22+-Liberia+when:7d&hl=en-US&gl=US&ceid=US:en"},
            {"name": "Patch Monrovia", "url": "https://patch.com/feeds/aol/california/monrovia"},
            {"name": "HeySoCal", "url": "https://heysocal.com/category/neighborhood/san-gabriel-valley/monroviaweekly/feed/"},
        ],
    },
    "sgv": {
        "label": "San Gabriel Valley",
        "feeds": [
            {"name": "Google News SGV", "url": "https://news.google.com/rss/search?q=%22San+Gabriel+Valley%22+when:7d&hl=en-US&gl=US&ceid=US:en"},
            {"name": "Pasadena Now", "url": "https://pasadenanow.com/main/feed"},
            {"name": "Colorado Blvd", "url": "https://www.coloradoboulevard.net/feed/"},
            {"name": "ABC7", "url": "https://abc7.com/feed/"},
        ],
    },
}


def fetch_feed(url, timeout=15):
    """Fetch and parse an RSS/Atom feed, return list of headline strings."""
    headlines = []
    try:
        req = Request(url, headers={"User-Agent": "SITAWARE-Bot/1.0"})
        with urlopen(req, timeout=timeout) as resp:
            data = resp.read(MAX_FEED_BYTES)
        root = ET.fromstring(data)
        # RSS 2.0
        for item in root.findall(".//item"):
            title_el = item.find("title")
            if title_el is not None and title_el.text:
                headlines.append(title_el.text.strip())
        # Atom
        if not headlines:
            ns = {"atom": "http://www.w3.org/2005/Atom"}
            for entry in root.findall(".//atom:entry", ns):
                title_el = entry.find("atom:title", ns)
                if title_el is not None and title_el.text:
                    headlines.append(title_el.text.strip())
        # Atom without namespace
        if not headlines:
            for entry in root.findall(".//entry"):
                title_el = entry.find("title")
                if title_el is not None and title_el.text:
                    headlines.append(title_el.text.strip())
    except Exception as e:
        print(f"  Warning: failed to fetch {url}: {e}", file=sys.stderr)
    return headlines[:20]  # Cap at 20 per feed


def call_anthropic(prompt, max_tokens=1024, retries=3):
    """Call the Anthropic API with retry on transient errors and return the text response."""
    body = json.dumps({
        "model": MODEL,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
    }).encode("utf-8")
    req = Request("https://api.anthropic.com/v1/messages", data=body, method="POST", headers={
        "Content-Type": "application/json",
        "x-api-key": ANTHROPIC_API_KEY,
        "anthropic-version": "2023-06-01",
    })
    last_err = None
    for attempt in range(retries):
        try:
            with urlopen(req, timeout=30) as resp:
                result = json.loads(resp.read())
            text = "".join(
                block.get("text", "")
                for block in result.get("content", [])
                if block.get("type") == "text"
            )
            if not text:
                raise ValueError(f"Empty text response from Anthropic: {result}")
            return text
        except HTTPError as e:
            err_body = ""
            try:
                err_body = e.read(1024).decode("utf-8", errors="replace")
            except Exception:
                pass
            last_err = RuntimeError(f"HTTP {e.code}: {err_body or e.reason}")
            if e.code in (429, 500, 502, 503, 529) and attempt < retries - 1:
                time.sleep(2 ** attempt)
                continue
            raise last_err from e
        except URLError as e:
            last_err = e
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
                continue
            raise
    raise last_err


def classify_relevance(column_label, headline_items):
    """Classify each headline as relevant or not for the given area."""
    if not headline_items:
        return {}
    # Classify every headline and include its source so local-outlet headlines
    # that omit the city name (e.g. "[Pasadena Now] City Council...") aren't
    # mistakenly dropped as non-local.
    headline_list = "\n".join(
        f"{i}: [{item['source']}] {item['headline']}"
        for i, item in enumerate(headline_items)
    )
    prompt = f"""You are classifying news headlines for a local dashboard focused on {column_label}, Southern California.

Each headline is prefixed with its feed source in brackets, e.g. [Pasadena Now] or [ABC7]. Use the source as geographic context: a local outlet like Monrovia Now, Pasadena Now, Colorado Blvd, Patch Monrovia, or HeySoCal often covers local city council, police, schools, utilities, and community events without repeating the city name in the headline — treat those local stories as RELEVANT unless they are clearly wire/national/statewide roundups or sports/entertainment.

For each headline below, decide if it is relevant to {column_label}. Mark headlines as IRRELEVANT (false) if they are:
- National or international news not specific to {column_label}
- Statewide California news or other-region stories that just happened to appear in a feed (especially from broad outlets like ABC7, Patch roundups, or Google News)
- Sports or entertainment news

Respond with ONLY a JSON object mapping the headline index number to true (relevant) or false (irrelevant). Example: {{"0": true, "1": false, "2": true}}

Headlines:
{headline_list}"""
    text = call_anthropic(prompt, max_tokens=2048)
    # Extract JSON from response
    try:
        # Find the JSON object in the response
        start = text.index("{")
        end = text.rindex("}") + 1
        return json.loads(text[start:end])
    except (ValueError, json.JSONDecodeError):
        # If parsing fails, assume all relevant
        print(f"  Warning: could not parse relevance flags for {column_label}", file=sys.stderr)
        return {str(i): True for i in range(len(headline_items))}


def main():
    if not ANTHROPIC_API_KEY:
        print("Error: ANTHROPIC_API_KEY not set", file=sys.stderr)
        sys.exit(1)

    # Load the existing file as a fallback for columns whose feeds or API calls fail
    existing = {}
    if SUMMARIES_FILE.exists():
        try:
            with open(SUMMARIES_FILE) as f:
                existing = json.load(f)
        except Exception:
            pass

    now = datetime.now(timezone.utc).isoformat()
    output = {"generated": now, "columns": {}}

    for col_key, col_config in COLUMNS.items():
        print(f"Processing {col_config['label']}...")
        all_headlines = []
        for feed in col_config["feeds"]:
            print(f"  Fetching {feed['name']}...")
            headlines = fetch_feed(feed["url"])
            print(f"    Got {len(headlines)} headlines")
            for h in headlines:
                all_headlines.append({"headline": h, "source": feed["name"]})

        if not all_headlines:
            print("  No headlines fetched, keeping previous flags")
            previous = existing.get("columns", {}).get(col_key, {})
            output["columns"][col_key] = {
                "headlines": previous.get("headlines", []),
                "relevance": previous.get("relevance", {}),
            }
            continue

        print("  Classifying relevance...")
        try:
            relevance = classify_relevance(col_config["label"], all_headlines)
            irrelevant_count = sum(1 for v in relevance.values() if not v)
            print(f"  Flagged {irrelevant_count}/{len(relevance)} as irrelevant")
            output["columns"][col_key] = {
                "headlines": all_headlines,
                "relevance": relevance,
            }
        except Exception as e:
            print(f"  Error classifying relevance: {e}", file=sys.stderr)
            previous = existing.get("columns", {}).get(col_key, {})
            if previous.get("relevance"):
                print("  Keeping previous flags after API error")
                output["columns"][col_key] = {
                    "headlines": previous.get("headlines", []),
                    "relevance": previous.get("relevance", {}),
                }
            else:
                output["columns"][col_key] = {
                    "headlines": all_headlines,
                    "relevance": {},
                }

    with open(SUMMARIES_FILE, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nWrote {SUMMARIES_FILE} at {now}")


if __name__ == "__main__":
    main()
