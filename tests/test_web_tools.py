import httpx
import pytest

from research_agent.tools_registry import make_tools
from research_agent.web_tools import (
    WebToolError,
    extract_text,
    fetch_url_text,
    format_search_results,
    parse_search_results,
    search_web,
)

SEARCH_HTML = """
<html><body>
<div class="result">
  <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fpython&amp;rut=abc">Python <b>Guide</b></a>
  <a class="result__snippet" href="#">Learn Python step by step.</a>
</div>
<div class="result">
  <a class="result__a" href="https://example.org/docs">Docs Page</a>
  <a class="result__snippet" href="#">Reference material.</a>
</div>
</body></html>
"""


def mock_client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True)


def test_parse_search_results_unwraps_redirects():
    results = parse_search_results(SEARCH_HTML)
    assert len(results) == 2
    assert results[0]["url"] == "https://example.com/python"
    assert results[0]["title"] == "Python Guide"
    assert results[0]["snippet"] == "Learn Python step by step."
    assert results[1]["url"] == "https://example.org/docs"


def test_parse_search_results_respects_limit():
    assert len(parse_search_results(SEARCH_HTML, max_results=1)) == 1


def test_parse_search_results_empty_page():
    assert parse_search_results("<html></html>") == []


def test_search_web_with_mock_transport():
    def handler(request):
        assert request.url.params["q"] == "python tutorial"
        return httpx.Response(200, text=SEARCH_HTML)

    results = search_web("python tutorial", client=mock_client(handler))
    assert results[0]["title"] == "Python Guide"


def test_search_web_offline_raises_web_error():
    def handler(request):
        raise httpx.ConnectError("no network", request=request)

    with pytest.raises(WebToolError):
        search_web("anything", client=mock_client(handler))


def test_search_web_http_error_raises_web_error():
    def handler(request):
        return httpx.Response(503, text="busy")

    with pytest.raises(WebToolError):
        search_web("anything", client=mock_client(handler))


def test_search_web_empty_query():
    with pytest.raises(WebToolError):
        search_web("   ")


def test_format_search_results_lists_sources():
    text = format_search_results("python", parse_search_results(SEARCH_HTML))
    assert "https://example.com/python" in text
    assert format_search_results("x", []).startswith("No web results")


def test_extract_text_skips_scripts_and_styles():
    html = "<html><head><title>T</title><style>.a{}</style></head><body><p>Hello world</p><script>var x=1;</script></body></html>"
    text = extract_text(html)
    assert "Hello world" in text
    assert "var x" not in text


def test_fetch_url_text_with_mock_transport():
    def handler(request):
        return httpx.Response(200, text="<html><body><h1>Title</h1><p>Body text here.</p></body></html>")

    text = fetch_url_text("https://example.com/page", client=mock_client(handler))
    assert "Body text here." in text
    assert "https://example.com/page" in text


def test_fetch_url_text_truncates_long_pages():
    long_body = "<html><body><p>" + ("word " * 5000) + "</p></body></html>"

    def handler(request):
        return httpx.Response(200, text=long_body)

    text = fetch_url_text("https://example.com", max_chars=300, client=mock_client(handler))
    assert "[truncated]" in text
    assert len(text) < 600


def test_fetch_url_text_rejects_bad_schemes():
    with pytest.raises(WebToolError):
        fetch_url_text("file:///etc/passwd")
    with pytest.raises(WebToolError):
        fetch_url_text("not a url")


def test_fetch_url_text_http_error():
    def handler(request):
        return httpx.Response(404, text="missing")

    with pytest.raises(WebToolError):
        fetch_url_text("https://example.com/nope", client=mock_client(handler))


def test_web_search_tool_never_crashes_offline(tmp_path):
    def handler(request):
        raise httpx.ConnectError("offline", request=request)

    tools = {tool.name: tool for tool in make_tools(tmp_path / "n.txt", http_client=mock_client(handler))}
    output = tools["web_search"].invoke({"query": "latest news"})
    assert output.startswith("Search unavailable:")


def test_fetch_url_tool_never_crashes_offline(tmp_path):
    def handler(request):
        raise httpx.ConnectError("offline", request=request)

    tools = {tool.name: tool for tool in make_tools(tmp_path / "n.txt", http_client=mock_client(handler))}
    output = tools["fetch_url"].invoke({"url": "https://example.com"})
    assert output.startswith("Fetch unavailable:")
