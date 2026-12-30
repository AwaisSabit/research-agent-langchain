"""Keyless web search and page fetching.

Search uses DuckDuckGo's plain HTML endpoint, which needs no API key.
Both helpers take an optional ``httpx.Client`` so tests can inject a
mock transport and never touch the network. Every failure is turned
into a readable message instead of an exception, so the agent loop
keeps going offline.
"""

from __future__ import annotations

import re
from html import unescape
from html.parser import HTMLParser
from urllib.parse import parse_qs, urlparse

import httpx

SEARCH_URL = "https://html.duckduckgo.com/html/"
_USER_AGENT = "Mozilla/5.0 (compatible; research-agent-langchain/0.1)"
_TIMEOUT = httpx.Timeout(15.0, connect=5.0)
_MAX_DOWNLOAD_BYTES = 1_000_000


class WebToolError(RuntimeError):
    """Raised when a web lookup cannot be completed."""


def _client_or_default(client: httpx.Client | None) -> tuple[httpx.Client, bool]:
    if client is not None:
        return client, False
    return httpx.Client(timeout=_TIMEOUT, follow_redirects=True), True


def _clean_html_text(fragment: str) -> str:
    text = re.sub(r"<[^>]+>", " ", fragment)
    return re.sub(r"\s+", " ", unescape(text)).strip()


def _unwrap_duckduckgo_url(href: str) -> str:
    href = unescape(href or "")
    if href.startswith("//"):
        href = "https:" + href
    parsed = urlparse(href)
    if "duckduckgo.com" in parsed.netloc and parsed.path.startswith("/l/"):
        targets = parse_qs(parsed.query).get("uddg")
        if targets:
            return targets[0]
    return href


def parse_search_results(html: str, max_results: int = 5) -> list[dict]:
    """Pull title, URL and snippet out of DuckDuckGo HTML results."""
    titles = re.findall(
        r'<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
        html or "",
        flags=re.IGNORECASE | re.DOTALL,
    )
    snippets = re.findall(
        r'class="result__snippet"[^>]*>(.*?)</a>',
        html or "",
        flags=re.IGNORECASE | re.DOTALL,
    )
    results = []
    for index, (href, title_html) in enumerate(titles[:max_results]):
        results.append(
            {
                "title": _clean_html_text(title_html),
                "url": _unwrap_duckduckgo_url(href),
                "snippet": _clean_html_text(snippets[index]) if index < len(snippets) else "",
            }
        )
    return results


def search_web(query: str, max_results: int = 5, client: httpx.Client | None = None) -> list[dict]:
    """Search the web and return a list of {title, url, snippet} dicts."""
    cleaned = (query or "").strip()
    if not cleaned:
        raise WebToolError("Empty search query.")
    http, owned = _client_or_default(client)
    try:
        response = http.get(
            SEARCH_URL,
            params={"q": cleaned},
            headers={"User-Agent": _USER_AGENT},
        )
        response.raise_for_status()
    except httpx.HTTPError as exc:
        raise WebToolError(f"Search request failed: {exc}") from None
    finally:
        if owned:
            http.close()
    return parse_search_results(response.text, max_results=max(1, min(int(max_results), 10)))


def format_search_results(query: str, results: list[dict]) -> str:
    if not results:
        return f"No web results found for {query!r}."
    lines = [f"Web results for {query!r}:"]
    for index, result in enumerate(results, start=1):
        lines.append(f"{index}. {result['title']}")
        lines.append(f"   {result['url']}")
        if result["snippet"]:
            lines.append(f"   {result['snippet']}")
    return "\n".join(lines)


class _TextExtractor(HTMLParser):
    _SKIP = {"script", "style", "noscript", "svg", "head"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self.parts: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in self._SKIP:
            self._skip_depth += 1

    def handle_endtag(self, tag):
        if tag in self._SKIP and self._skip_depth:
            self._skip_depth -= 1

    def handle_data(self, data):
        if not self._skip_depth and data.strip():
            self.parts.append(data.strip())


def extract_text(html: str) -> str:
    parser = _TextExtractor()
    try:
        parser.feed(html or "")
    except Exception:
        return _clean_html_text(html or "")
    return re.sub(r"\s+", " ", " ".join(parser.parts)).strip()


def fetch_url_text(
    url: str,
    max_chars: int = 6000,
    client: httpx.Client | None = None,
) -> str:
    """Fetch a page and return its readable text, capped in size."""
    cleaned = (url or "").strip()
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise WebToolError(f"Only http/https URLs can be fetched, got: {url!r}")
    http, owned = _client_or_default(client)
    try:
        response = http.get(cleaned, headers={"User-Agent": _USER_AGENT})
        response.raise_for_status()
        raw = response.content[:_MAX_DOWNLOAD_BYTES]
    except httpx.HTTPError as exc:
        raise WebToolError(f"Could not fetch {cleaned}: {exc}") from None
    finally:
        if owned:
            http.close()
    text = extract_text(raw.decode(response.encoding or "utf-8", errors="replace"))
    if not text:
        return f"No readable text found at {cleaned}."
    cap = max(200, min(int(max_chars), 50000))
    if len(text) > cap:
        text = text[:cap].rstrip() + " ... [truncated]"
    return f"Text from {cleaned}:\n{text}"
