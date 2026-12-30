"""Refresh a local RSS snapshot from fixed public feeds, without sending queries."""
import html
import json
import os
import re
import tempfile
from datetime import datetime, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import urlsplit

import requests
from lxml import etree
from .temporal_validity import vn_time

STORE = Path(__file__).resolve().parents[1] / "datasets" / "news_feed.json"
FEEDS = tuple(f"https://{host}/rss/{topic}.rss"
              for host in ("vnexpress.net", "tuoitre.vn")
              for topic in ("kinh-doanh", "giao-duc", "thoi-su"))


def read_feed(path=STORE):
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf8"))["items"]


def parse_feed(raw, url, now):
    parser = etree.XMLParser(resolve_entities=False, no_network=True, load_dtd=False)
    root = etree.fromstring(raw, parser)
    host = urlsplit(url).hostname
    for item in root.findall("./channel/item"):
        link = (item.findtext("link") or "").strip()
        parts = urlsplit(link)
        if parts.scheme != "https" or parts.hostname != host or parts.username:
            continue
        raw_date = " ".join((item.findtext("pubDate") or "").split())
        try:
            if host == "tuoitre.vn" and "/" in raw_date:
                # This publisher uses US month/day ordering with AM/PM.
                stamp = datetime.strptime(raw_date, "%m/%d/%Y %I:%M:%S %p")
            else:
                stamp = vn_time(parsedate_to_datetime(raw_date))
        except (TypeError, ValueError, OverflowError):
            continue
        if not now - timedelta(days=30) <= stamp <= now:
            continue
        title = (item.findtext("title") or "").strip()[:300]
        summary = html.unescape(re.sub(r"<[^>]*>", " ", item.findtext("description") or ""))
        text = " ".join((title + ". " + summary).split())[:850]
        if title and len(text) >= 45:
            yield dict(url=link, domain=host, title=title, text=text,
                       published_at=stamp.isoformat(), fetched_at=now.isoformat())


def refresh(path=STORE, feeds=FEEDS):
    now = vn_time()
    records = {r["url"]:r for r in read_feed(path)
               if r["published_at"] >= (now-timedelta(days=30)).isoformat()}
    counts = {}
    for url in feeds:
        if url not in FEEDS:
            raise ValueError("Unknown feed")
        try:
            with requests.get(url, timeout=(4, 8), allow_redirects=False, stream=True) as response:
                if response.status_code != 200:
                    counts[url] = f"HTTP {response.status_code}"
                    continue
                raw = bytearray()
                for block in response.iter_content(65536):
                    raw.extend(block)
                    if len(raw) > 3_000_000:
                        raise ValueError("RSS size limit")
            items = list(parse_feed(bytes(raw), url, vn_time()))
            counts[url] = len(items)
            for item in items:
                records[item["url"]] = item
        except (requests.RequestException, ValueError, etree.XMLSyntaxError) as exc:
            counts[url] = type(exc).__name__
    if any(isinstance(n,int) and n for n in counts.values()):
        rows = sorted(records.values(), key=lambda x:x["published_at"], reverse=True)[:2000]
        with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf8", delete=False) as f:
            json.dump(dict(updated=vn_time().isoformat(), items=rows), f, ensure_ascii=False)
        os.replace(f.name, path)
    return counts


if __name__ == "__main__":
    print(refresh())
