import httpx
import respx
from ragpipe.crawling.urls import normalize_url, in_allowed_domains
from ragpipe.crawling.robots import RobotsCache
from ragpipe.crawling.sitemap import parse_sitemap
from ragpipe.crawling.extract import extract_page


def test_normalize_url():
    assert normalize_url("HTTP://Example.com:80/a/../b#frag") == "http://example.com/b"
    assert normalize_url("c?x=1", base="https://example.com/a/b") == "https://example.com/a/c?x=1"
    assert normalize_url("mailto:a@b.c") is None and normalize_url("javascript:void(0)") is None


def test_allowed_domains():
    assert in_allowed_domains("https://docs.example.com/x", ["example.com"])
    assert not in_allowed_domains("https://evil-example.com/", ["example.com"])


def test_parse_sitemap():
    urlset = '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9"><url><loc>https://e.com/a</loc></url></urlset>'
    index = '<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9"><sitemap><loc>https://e.com/s2.xml</loc></sitemap></sitemapindex>'
    assert parse_sitemap(urlset) == (["https://e.com/a"], [])
    assert parse_sitemap(index) == ([], ["https://e.com/s2.xml"])


@respx.mock
async def test_robots():
    respx.get("https://e.com/robots.txt").respond(200, text="User-agent: *\nDisallow: /private")
    respx.get("https://f.com/robots.txt").respond(404)
    async with httpx.AsyncClient() as c:
        r = RobotsCache(c, "ragpipe-crawler/0.1")
        assert await r.allowed("https://e.com/public") and not await r.allowed("https://e.com/private/x")
        assert await r.allowed("https://f.com/anything")
    assert respx.calls.call_count == 2  # cached per origin


ARTICLE = ("<html><head><title>Guide</title></head><body><nav><a href='/home'>Home</a></nav>"
           "<article><h1>Guide</h1><p>" + "Chunking splits long documents into retrievable pieces. " * 8 +
           "</p><a href='/next#top'>Next</a> <a href='mailto:x@y.z'>mail</a></article></body></html>")


def test_extract_page():
    doc, links = extract_page("https://e.com/guide", ARTICLE, "2026-12-13T00:00:00Z")
    assert "Chunking splits long documents" in doc.page_content
    assert doc.metadata["source"] == "https://e.com/guide" and doc.metadata["title"] == "Guide"
    assert links == ["https://e.com/home", "https://e.com/next"]


def test_extract_empty_page():
    doc, links = extract_page("https://e.com/x", "<html><body></body></html>", "t")
    assert doc is None and links == []
