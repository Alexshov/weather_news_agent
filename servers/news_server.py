"""
MCP Server: GNews API
Provides news search and top-headlines tools.
A free GNews API key is required (sign up at https://gnews.io — no credit card).
The key is read from the GNEWS_API_KEY environment variable.
"""

import os
import httpx
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("news-server")

GNEWS_BASE = "https://gnews.io/api/v4"

VALID_LANGUAGES = {
    "ar",
    "zh",
    "nl",
    "en",
    "fr",
    "de",
    "el",
    "he",
    "hi",
    "it",
    "ja",
    "ml",
    "mr",
    "no",
    "pt",
    "ro",
    "ru",
    "es",
    "sv",
    "ta",
    "te",
    "uk",
}

VALID_CATEGORIES = {
    "general",
    "world",
    "nation",
    "business",
    "technology",
    "entertainment",
    "sports",
    "science",
    "health",
}


def _get_api_key() -> str:
    key = os.environ.get("GNEWS_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "GNEWS_API_KEY environment variable is not set. "
            "Get a free key at https://gnews.io (no credit card required)."
        )
    return key


@mcp.tool()
async def search_news(
    query: str,
    language: str = "en",
    max_results: int = 5,
    country: str = "",
) -> dict:
    """
    Search for news articles matching a query using GNews.

    Args:
        query: Search keywords or phrase (e.g. 'artificial intelligence', 'climate change')
        language: 2-letter language code (default 'en'). Supported: en, fr, de, es, it, pt, ru, zh, ja, ar, …
        max_results: Number of articles to return (1–10, default 5)
        country: Optional 2-letter ISO country code to restrict results (e.g. 'us', 'gb', 'fr')

    Returns:
        Dictionary with list of articles (title, description, url, source, publishedAt).
    """
    api_key = _get_api_key()
    max_results = max(1, min(max_results, 10))
    lang = language.lower() if language.lower() in VALID_LANGUAGES else "en"

    params: dict = {
        "q": query,
        "lang": lang,
        "max": max_results,
        "apikey": api_key,
    }
    if country:
        params["country"] = country.lower()

    async with httpx.AsyncClient(timeout=15) as client:
        resp = await client.get(f"{GNEWS_BASE}/search", params=params)
        resp.raise_for_status()
        data = resp.json()

    articles = [
        {
            "title": a.get("title", ""),
            "description": a.get("description", ""),
            "content_snippet": (a.get("content") or "")[:300],
            "url": a.get("url", ""),
            "image_url": a.get("image", ""),
            "published_at": a.get("publishedAt", ""),
            "source_name": a.get("source", {}).get("name", ""),
            "source_url": a.get("source", {}).get("url", ""),
        }
        for a in data.get("articles", [])
    ]

    return {
        "query": query,
        "total_articles_found": data.get("totalArticles", len(articles)),
        "articles": articles,
    }


@mcp.tool()
async def get_top_headlines(
    category: str = "general",
    language: str = "en",
    country: str = "us",
    max_results: int = 5,
) -> dict:
    """
    Get current top news headlines by category and/or country.

    Args:
        category: News category — one of: general, world, nation, business,
                  technology, entertainment, sports, science, health (default 'general')
        language: 2-letter language code (default 'en')
        country: 2-letter country code (default 'us')
        max_results: Number of headlines to return (1–10, default 5)

    Returns:
        Dictionary with list of top headline articles.
    """
    api_key = _get_api_key()
    max_results = max(1, min(max_results, 10))
    cat = category.lower() if category.lower() in VALID_CATEGORIES else "general"
    lang = language.lower() if language.lower() in VALID_LANGUAGES else "en"

    params: dict = {
        "category": cat,
        "lang": lang,
        "country": country.lower(),
        "max": max_results,
        "apikey": api_key,
    }

    async with httpx.AsyncClient(timeout=15) as client:
        resp = await client.get(f"{GNEWS_BASE}/top-headlines", params=params)
        resp.raise_for_status()
        data = resp.json()

    articles = [
        {
            "title": a.get("title", ""),
            "description": a.get("description", ""),
            "content_snippet": (a.get("content") or "")[:300],
            "url": a.get("url", ""),
            "image_url": a.get("image", ""),
            "published_at": a.get("publishedAt", ""),
            "source_name": a.get("source", {}).get("name", ""),
            "source_url": a.get("source", {}).get("url", ""),
        }
        for a in data.get("articles", [])
    ]

    return {
        "category": cat,
        "country": country,
        "language": lang,
        "total_articles_found": data.get("totalArticles", len(articles)),
        "articles": articles,
    }


@mcp.tool()
async def get_latest_news(
    topic: str,
    language: str = "en",
    max_results: int = 5,
) -> dict:
    """
    Get the latest breaking news articles on a specific topic.
    Articles are sorted by publication date (newest first).

    Args:
        topic: Topic or keyword to search for (e.g. 'Bitcoin', 'Tesla', 'Ukraine war')
        language: 2-letter language code (default 'en')
        max_results: Number of articles to return (1–10, default 5)

    Returns:
        Dictionary with the most recent articles on the topic.
    """
    api_key = _get_api_key()
    max_results = max(1, min(max_results, 10))
    lang = language.lower() if language.lower() in VALID_LANGUAGES else "en"

    params: dict = {
        "q": topic,
        "lang": lang,
        "max": max_results,
        "sortby": "publishedAt",
        "apikey": api_key,
    }

    async with httpx.AsyncClient(timeout=15) as client:
        resp = await client.get(f"{GNEWS_BASE}/search", params=params)
        resp.raise_for_status()
        data = resp.json()

    articles = [
        {
            "title": a.get("title", ""),
            "description": a.get("description", ""),
            "content_snippet": (a.get("content") or "")[:300],
            "url": a.get("url", ""),
            "image_url": a.get("image", ""),
            "published_at": a.get("publishedAt", ""),
            "source_name": a.get("source", {}).get("name", ""),
            "source_url": a.get("source", {}).get("url", ""),
        }
        for a in data.get("articles", [])
    ]

    return {
        "topic": topic,
        "total_articles_found": data.get("totalArticles", len(articles)),
        "articles": articles,
    }


if __name__ == "__main__":
    mcp.run(transport="stdio")
