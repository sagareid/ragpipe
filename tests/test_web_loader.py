# tests/test_web_loader.py
import httpx, pytest, respx
from ragpipe.config import CrawlingConfig
from ragpipe.crawling.web_loader import WebCrawlerLoader

BODY = "Retrieval augmented generation needs good chunks. " * 6

def page(title, links=()):
    a = "".join(f"<a href='{l}'>x</a>" for l in links)
    return f"<html><head><title>{title}</title></head><body><article><p>{title}. {BODY}</p>{a}</article></body></html>"

def html(text):
    return httpx.Response(200, text=text, headers={"Content-Type": "text/html; charset=utf-8"})

def cfg(**kw):
    return CrawlingConfig(**{"seeds": ["https://e.com/"], "delay_s": 0, "retries": 1, "max_depth": 2, **kw})

def titles(docs):
    return sorted(d.metadata["title"] for d in docs)

@pytest.fixture
def site():
    with respx.mock(assert_all_called=False) as m:
        m.get("https://e.com/robots.txt", name="robots").respond(200, text="User-agent: *\nDisallow: /private")
        m.get("https://e.com/", name="home").mock(return_value=html(page("Home",
            ["/a", "/b", "/private/c", "https://other.com/x", "/file.pdf", "/moved"])))
        m.get("https://e.com/a", name="a").mock(return_value=html(page("A", ["/a/deep"])))
        m.get("https://e.com/a/deep", name="deep").mock(return_value=html(page("Deep")))
        m.get("https://e.com/b", name="b").mock(side_effect=[httpx.Response(503), html(page("B"))])
        m.get("https://e.com/private/c", name="private").mock(return_value=html(page("Private")))
        m.get("https://e.com/file.pdf", name="pdf").respond(200, content=b"%PDF", headers={"Content-Type": "application/pdf"})
        m.get("https://e.com/moved", name="moved").respond(301, headers={"Location": "https://other.com/landing"})
        m.route(host="other.com", name="other").respond(200)
        yield m

async def test_crawls_within_depth(site):
    r = await WebCrawlerLoader(cfg(max_depth=1)).acrawl()
    assert titles(r.documents) == ["A", "B", "Home"]
    assert not site["deep"].called

async def test_depth_two_reaches_deep(site):
    r = await WebCrawlerLoader(cfg(max_depth=2)).acrawl()
    assert "Deep" in titles(r.documents)

async def test_respects_robots(site):
    await WebCrawlerLoader(cfg()).acrawl()
    assert not site["private"].called

async def test_never_leaves_domain(site):
    await WebCrawlerLoader(cfg()).acrawl()
    assert not site["other"].called

async def test_offdomain_redirect_not_followed(site):
    r = await WebCrawlerLoader(cfg()).acrawl()
    assert site["moved"].called and not site["other"].called
    assert all("other.com" not in d.metadata["source"] for d in r.documents)

async def test_skips_pdf(site):
    r = await WebCrawlerLoader(cfg()).acrawl()
    assert site["pdf"].called
    assert all(not d.metadata["source"].endswith(".pdf") for d in r.documents)
    assert not any("file.pdf" in e for e in r.errors)

async def test_retries_5xx(site):
    r = await WebCrawlerLoader(cfg()).acrawl()
    assert "B" in titles(r.documents) and site["b"].call_count == 2

async def test_max_pages(site):
    r = await WebCrawlerLoader(cfg(max_pages=2)).acrawl()
    assert len(r.documents) <= 2

async def test_sitemap_only(site):
    site.get("https://e.com/sitemap.xml", name="sitemap").respond(200, text=(
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
        '<url><loc>https://e.com/a</loc></url><url><loc>https://e.com/b</loc></url></urlset>'))
    r = await WebCrawlerLoader(cfg(seeds=[], sitemaps=["https://e.com/sitemap.xml"], max_depth=0)).acrawl()
    assert titles(r.documents) == ["A", "B"]

def test_lazy_load_is_langchain_loader(site):
    docs = WebCrawlerLoader(cfg(max_depth=0)).load()
    assert [d.metadata["source_type"] for d in docs] == ["web"]


class _ExplodingBody(httpx.AsyncByteStream):
    async def __aiter__(self):
        raise AssertionError("non-HTML body was downloaded")
        yield b""


async def test_non_html_body_not_downloaded(site):
    site["pdf"].mock(return_value=httpx.Response(
        200, headers={"Content-Type": "application/pdf"}, stream=_ExplodingBody()))
    r = await WebCrawlerLoader(cfg()).acrawl()
    assert site["pdf"].called and not any("file.pdf" in e for e in r.errors)
