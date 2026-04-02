"""
External data tools: NewsData.io + YouTube + Reddit + RSS.
बाहरी APIs — graceful degradation अगर keys missing हों।
"""
from __future__ import annotations

import logging
import xml.etree.ElementTree as ET
from typing import Any

import requests

import config

logger = logging.getLogger(__name__)

_DEFAULT_RSS_FEEDS: tuple[str, ...] = (
    "https://feeds.bbci.co.uk/news/world/rss.xml",
    "https://www.aljazeera.com/xml/rss/all.xml",
    "https://feeds.feedburner.com/NationalGeographic",
    "https://www.sciencedaily.com/rss/all.xml",
    "https://feeds.bbci.co.uk/news/science_and_environment/rss.xml",
    "https://feeds.bbci.co.uk/news/education/rss.xml",
    "https://feeds.bbci.co.uk/news/health/rss.xml",
    "https://feeds.bbci.co.uk/news/technology/rss.xml",
)


def _rss_feed_urls() -> list[str]:
    raw = (config.RSS_FEED_URLS or "").strip()
    if raw:
        return [u.strip() for u in raw.split(",") if u.strip()]
    return list(_DEFAULT_RSS_FEEDS)


def _strip_xml_ns(elem: ET.Element) -> None:
    for e in elem.iter():
        if "}" in e.tag:
            e.tag = e.tag.split("}", 1)[1]


def fetch_rss_headlines(max_items: int = 14) -> list[dict[str, Any]]:
    """Fetch free RSS feeds (no API key). Returns unified headline dicts."""
    out: list[dict[str, Any]] = []
    for feed_url in _rss_feed_urls():
        if len(out) >= max_items:
            break
        try:
            r = requests.get(feed_url, timeout=25, headers={"User-Agent": "GeoPredictAgent/1.0 RSS"})
            r.raise_for_status()
            root = ET.fromstring(r.content)
            _strip_xml_ns(root)
            channel = root.find("channel")
            if channel is not None:
                items = channel.findall("item")
            else:
                items = root.findall(".//item")
            for it in items:
                if len(out) >= max_items:
                    break
                title_el = it.find("title")
                link_el = it.find("link")
                desc_el = it.find("description")
                date_el = it.find("pubDate")
                title = (title_el.text or "").strip() if title_el is not None and title_el.text else ""
                link = (link_el.text or "").strip() if link_el is not None and link_el.text else ""
                desc = (desc_el.text or "").strip() if desc_el is not None and desc_el.text else ""
                pub = (date_el.text or "").strip() if date_el is not None and date_el.text else ""
                if not title:
                    continue
                out.append(
                    {
                        "title": title,
                        "description": desc[:2000],
                        "link": link,
                        "pubDate": pub,
                        "source_id": f"rss:{feed_url[:48]}",
                    }
                )
        except Exception as e:
            logger.warning("RSS fetch failed for %s: %s", feed_url, e)
            continue
    return out[:max_items]


def fetch_reddit_hot(max_items: int = 10) -> list[dict[str, Any]]:
    """
    Reddit /r/*/hot via application-only OAuth (read-only, free app).
    https://github.com/reddit-archive/reddit/wiki/OAuth2#application-only-oauth
    """
    if not (
        config.REDDIT_CLIENT_ID
        and config.REDDIT_CLIENT_SECRET
        and (config.REDDIT_USER_AGENT or "").strip()
    ):
        logger.warning("Reddit OAuth not configured — skipping Reddit fetch.")
        return []

    ua = config.REDDIT_USER_AGENT.strip()
    try:
        auth = requests.auth.HTTPBasicAuth(config.REDDIT_CLIENT_ID, config.REDDIT_CLIENT_SECRET)
        tr = requests.post(
            "https://www.reddit.com/api/v1/access_token",
            auth=auth,
            data={"grant_type": "client_credentials"},
            headers={"User-Agent": ua},
            timeout=20,
        )
        tr.raise_for_status()
        token = (tr.json() or {}).get("access_token")
        if not token:
            return []

        sr = config.REDDIT_SUBREDDITS.strip().replace(" ", "")
        url = f"https://oauth.reddit.com/r/{sr}/hot"
        headers = {"Authorization": f"bearer {token}", "User-Agent": ua}
        rr = requests.get(
            url,
            headers=headers,
            params={"limit": max(1, min(max_items, 25)), "raw_json": 1},
            timeout=25,
        )
        rr.raise_for_status()
        children = ((rr.json() or {}).get("data") or {}).get("children") or []
        out: list[dict[str, Any]] = []
        for ch in children:
            if len(out) >= max_items:
                break
            d = ch.get("data") or {}
            if d.get("stickied"):
                continue
            title = (d.get("title") or "").strip()
            if not title:
                continue
            selftext = (d.get("selftext") or "").strip()[:600]
            permalink = d.get("permalink") or ""
            link = f"https://www.reddit.com{permalink}" if permalink else (d.get("url") or "")
            out.append(
                {
                    "title": title,
                    "description": selftext,
                    "link": link,
                    "pubDate": str(d.get("created_utc") or ""),
                    "source_id": f"reddit:{d.get('subreddit') or ''}",
                }
            )
        return out
    except Exception as e:
        logger.exception("Reddit fetch failed: %s", e)
        return []


def fetch_newsdata_headlines(
    query: str = "geopolitics OR diplomacy OR war OR climate",
    language: str = "en",
    max_items: int = 12,
) -> list[dict[str, Any]]:
    """
    NewsData.io latest news.
    Docs: https://newsdata.io/documentation
    """
    if not config.NEWSDATA_API_KEY:
        logger.warning("NEWSDATA_API_KEY missing — using offline stub headlines.")
        return _stub_headlines(query, max_items)

    url = "https://newsdata.io/api/1/news"
    params = {
        "apikey": config.NEWSDATA_API_KEY,
        "q": query,
        "language": language,
    }
    try:
        r = requests.get(url, params=params, timeout=25)
        r.raise_for_status()
        data = r.json()
        results = data.get("results") or []
        out: list[dict[str, Any]] = []
        for it in results[:max_items]:
            out.append(
                {
                    "title": it.get("title") or "",
                    "description": it.get("description") or it.get("content") or "",
                    "link": it.get("link") or "",
                    "pubDate": it.get("pubDate") or "",
                    "source_id": it.get("source_id") or "",
                }
            )
        return out
    except Exception as e:
        logger.exception("NewsData fetch failed: %s", e)
        return _stub_headlines(query, max_items)


def _stub_headlines(query: str, max_items: int) -> list[dict[str, Any]]:
    base = [
        "Diplomatic talks continue amid regional tensions",
        "Climate summit highlights accelerated adaptation funding",
        "Technology export controls debated in legislature",
        "Humanitarian corridor discussed for conflict zone",
        "Cyber incident reported against critical infrastructure",
    ]
    out = []
    for i, t in enumerate(base[:max_items]):
        out.append(
            {
                "title": f"{t} ({query[:40]})",
                "description": "Stub article body for offline/dev mode.",
                "link": "https://example.com",
                "pubDate": "",
                "source_id": "stub",
            }
        )
    return out


def fetch_youtube_snippets(query: str = "geopolitics news today", max_items: int = 5) -> list[dict[str, Any]]:
    """YouTube Data API v3 search."""
    if not config.YOUTUBE_API_KEY:
        logger.warning("YOUTUBE_API_KEY missing — skipping YouTube snippets.")
        return []

    url = "https://www.googleapis.com/youtube/v3/search"
    params = {
        "key": config.YOUTUBE_API_KEY,
        "q": query,
        "part": "snippet",
        "type": "video",
        "maxResults": max_items,
    }
    try:
        r = requests.get(url, params=params, timeout=25)
        r.raise_for_status()
        data = r.json()
        items = data.get("items") or []
        out: list[dict[str, Any]] = []
        for it in items:
            sn = it.get("snippet") or {}
            out.append(
                {
                    "title": sn.get("title") or "",
                    "description": sn.get("description") or "",
                    "channelTitle": sn.get("channelTitle") or "",
                    "publishedAt": sn.get("publishedAt") or "",
                }
            )
        return out
    except Exception as e:
        logger.exception("YouTube fetch failed: %s", e)
        return []
