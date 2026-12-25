# tests/test_web_loader.py
import json

import httpx, pytest, respx
from ragpipe.config import CrawlingConfig
from ragpipe.crawling.cache import CrawlCache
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


# Conditional crawling

LM = "Wed, 01 Jan 2025 00:00:00 GMT"


class Site:
    """Pages with validators: answers 304 when the request carries the current ETag."""

    def __init__(self, router):
        self.router, self.pages, self.log = router, {}, []
        router.get("https://e.com/robots.txt").respond(200, text="User-agent: *\nDisallow: /private")
        router.route(host="e.com").mock(side_effect=self.serve)
        self.put("/", "Home", ["/a", "/b"])
        self.put("/a", "A", ["/a/deep"])
        self.put("/a/deep", "Deep")
        self.put("/b", "B")

    def put(self, path, title, links=(), etag=None):
        self.pages[path] = (page(title, links), etag or f'"{title}"')

    def serve(self, request):
        path = request.url.path
        self.log.append((path, request.headers.get("If-None-Match"),
                         request.headers.get("If-Modified-Since")))
        got = self.pages.get(path, 404)
        if isinstance(got, Exception):
            raise got
        if isinstance(got, int):
            return httpx.Response(got)
        if isinstance(got, httpx.Response):
            return got
        text, etag = got
        if request.headers.get("If-None-Match") == etag:
            return httpx.Response(304)
        return httpx.Response(200, text=text, headers={
            "Content-Type": "text/html", "ETag": etag, "Last-Modified": LM})

    def requests(self, path):
        return [entry[1:] for entry in self.log if entry[0] == path]


@pytest.fixture
def web():
    with respx.mock(assert_all_called=False) as router:
        yield Site(router)


async def crawl(web, previous=None, cache=None, **kw):
    """One crawl; returns (result, documents by URL, cache) and resets the request log."""
    web.log.clear()
    cache = CrawlCache() if cache is None else cache
    result = await WebCrawlerLoader(cfg(**kw), previous or {}, cache).acrawl()
    return result, {d.metadata["source"]: d for d in result.documents}, cache


ALL_URLS = {"https://e.com/", "https://e.com/a", "https://e.com/a/deep", "https://e.com/b"}


async def test_sends_validators(web):
    _, docs, cache = await crawl(web)
    assert web.requests("/a") == [(None, None)]
    await crawl(web, docs, cache)
    assert web.requests("/a") == [('"A"', LM)]


async def test_weak_etag_sent_unchanged(web):
    web.put("/a", "A", etag='W/"v1"')
    _, docs, cache = await crawl(web)
    await crawl(web, docs, cache)
    assert web.requests("/a")[0][0] == 'W/"v1"'


async def test_304_reuses_doc_and_links(web):
    _, docs, cache = await crawl(web)
    result, again, _ = await crawl(web, docs, cache)
    assert set(again) == ALL_URLS and not result.errors and not result.reused_only
    assert all(again[url] is docs[url] for url in docs)  # not processed twice
    assert web.requests("/a/deep")  # reached only through pages that answered 304


async def test_304_links_follow_the_same_rules(web):
    web.put("/", "Home", ["/a", "/private/x", "https://other.com/x", "/b"])
    _, docs, cache = await crawl(web)
    cache.entries["https://e.com/"]["links"].append("https://other.com/y")
    _, again, _ = await crawl(web, docs, cache, exclude_patterns=["/b$"], max_depth=1)
    assert set(again) == {"https://e.com/", "https://e.com/a"}
    assert [path for path, *_ in web.log] == ["/", "/a"]


async def test_max_depth_change_between_runs(web):
    _, docs, cache = await crawl(web, max_depth=0)
    _, again, _ = await crawl(web, docs, cache, max_depth=2)
    assert set(again) == ALL_URLS


async def test_304_counts_towards_max_pages(web):
    _, docs, cache = await crawl(web, max_pages=2, concurrency=1)
    _, again, _ = await crawl(web, docs, cache, max_pages=2, concurrency=1)
    assert set(again) == set(docs) == {"https://e.com/", "https://e.com/a"}
    assert not web.requests("/b")


async def test_304_without_previous_doc(web):
    _, docs, cache = await crawl(web)
    del docs["https://e.com/a"]
    result, again, _ = await crawl(web, docs, cache)
    assert web.requests("/a") == [('"A"', LM), (None, None)]
    assert set(again) == ALL_URLS and not result.errors


@pytest.mark.parametrize("have_cache", [False, True])
async def test_304_to_unconditional_request_is_an_error(web, have_cache):
    _, docs, cache = await crawl(web)
    web.pages["/a"] = 304
    if not have_cache:
        cache, docs = CrawlCache(), {}
    else:
        del docs["https://e.com/a"]
    result, again, _ = await crawl(web, docs, cache)
    assert len(web.requests("/a")) == (2 if have_cache else 1)  # never loops
    assert "https://e.com/a" not in again
    assert any("/a: HTTP 304" in e for e in result.errors)


@pytest.mark.parametrize("failure", [httpx.ConnectError("down"), 500, 503, 401, 403, 408, 429,
                                     httpx.Response(200, headers={"Content-Type": "text/html"},
                                                    stream=_ExplodingBody())])
async def test_failed_page_keeps_previous_doc(web, failure):
    _, docs, cache = await crawl(web)
    entry = dict(cache.entries["https://e.com/a"])
    web.pages["/a"] = failure
    result, again, cache = await crawl(web, docs, cache)
    assert again["https://e.com/a"] is docs["https://e.com/a"]
    assert cache.entries["https://e.com/a"] == entry
    assert any(e.startswith("https://e.com/a: ") for e in result.errors)
    assert "https://e.com/a/deep" in again and not result.reused_only


async def test_failed_seed_keeps_linked_pages(web):
    _, docs, cache = await crawl(web)
    web.pages["/"] = httpx.ConnectError("down")
    result, again, _ = await crawl(web, docs, cache)
    assert set(again) == ALL_URLS and result.errors and not result.reused_only


async def test_kept_pages_count_towards_max_pages(web):
    _, docs, cache = await crawl(web, max_pages=2, concurrency=1)
    web.pages["/"] = 503
    _, again, _ = await crawl(web, docs, cache, max_pages=2, concurrency=1)
    assert set(again) == set(docs)


@pytest.mark.parametrize("status", [404, 410])
async def test_gone_page_dropped(web, status):
    _, docs, cache = await crawl(web)
    web.pages["/a"] = status
    result, again, cache = await crawl(web, docs, cache)
    assert set(again) == {"https://e.com/", "https://e.com/b"}
    assert "https://e.com/a" not in cache.entries
    assert any(f"/a: HTTP {status}" in e for e in result.errors)


async def test_redirected_page_dropped_and_validators_stay_with_their_url(web):
    _, docs, cache = await crawl(web)
    web.pages["/a"] = httpx.Response(301, headers={"Location": "/new"})
    web.put("/new", "New")
    _, again, cache = await crawl(web, docs, cache)
    assert "https://e.com/a" not in again and "https://e.com/a" not in cache.entries
    assert "https://e.com/new" in again and web.requests("/new") == [(None, None)]


async def test_unreached_page_not_kept(web):
    _, docs, cache = await crawl(web)
    web.put("/", "Home", ["/b"], etag='"Home2"')
    _, again, cache = await crawl(web, docs, cache)
    assert set(again) == set(cache.entries) == {"https://e.com/", "https://e.com/b"}


async def test_duplicate_content_keeps_the_same_url(web):
    web.put("/b", "A")
    web.pages["/b"] = (web.pages["/a"][0].replace("/a/deep", "/a/deep"), '"copy"')
    _, docs, cache = await crawl(web)
    for _ in range(2):
        result, again, cache = await crawl(web, docs, cache)
        assert set(again) == set(docs) and not result.errors
        assert len(web.requests("/b")) == 1  # no validators for a page without a document


async def test_nothing_answered_is_reused_only(web):
    _, docs, cache = await crawl(web)
    web.pages = {path: httpx.ConnectError("down") for path in web.pages}
    result, again, _ = await crawl(web, docs, cache)
    assert result.reused_only and set(again) == ALL_URLS


async def test_failed_sitemap_keeps_its_pages(web):
    web.pages["/s.xml"] = httpx.Response(200, text=(
        '<urlset><url><loc>https://e.com/b</loc></url></urlset>'))
    kw = {"seeds": [], "sitemaps": ["https://e.com/s.xml"]}
    _, docs, cache = await crawl(web, **kw)
    web.pages["/s.xml"] = 503
    result, again, _ = await crawl(web, docs, cache, **kw)
    assert set(again) == {"https://e.com/b"} and any("s.xml" in e for e in result.errors)


async def test_cache_round_trip(web, tmp_path):
    _, docs, cache = await crawl(web)
    cache.save(tmp_path / "crawl_cache.json")
    assert CrawlCache.load(tmp_path / "crawl_cache.json").entries == cache.entries
    assert not list(tmp_path.glob("*.tmp"))


async def test_cache_from_another_folder_ignored(web, tmp_path):
    _, _, cache = await crawl(web)
    cache.save(tmp_path / "one" / "crawl_cache.json")
    (tmp_path / "two").mkdir()
    copy = tmp_path / "two" / "crawl_cache.json"
    copy.write_bytes((tmp_path / "one" / "crawl_cache.json").read_bytes())
    assert CrawlCache.load(copy).entries == {}


@pytest.mark.parametrize("content", [
    b"not json", b"\xff\xfe", b"[]", b'{"u": 1}', b'{"u": {}}', b"[" * 100_000,
    b'{"u": {"etag": 1, "last_modified": null, "links": []}}',
    b'{"u": {"etag": null, "last_modified": null, "links": "x"}}',
    b'{"u": {"etag": null, "last_modified": null, "links": [1]}}',
    b'{"u": {"etag": "a\\r\\nX: y", "last_modified": null, "links": []}}'])
def test_corrupt_cache_ignored(tmp_path, content):
    path = tmp_path / "crawl_cache.json"
    if content.startswith(b'{"u": {"'):  # right folder, so only the shape is wrong
        data = json.loads(content)
        data["u"]["folder"] = str(tmp_path.resolve())
        content = json.dumps(data).encode()
    path.write_bytes(content)
    assert CrawlCache.load(path).entries == {}
    assert CrawlCache.load(tmp_path / "missing.json").entries == {}


async def test_without_new_arguments_no_validators(web):
    for _ in range(2):
        web.log.clear()
        result = await WebCrawlerLoader(cfg()).acrawl()
        assert len(result.documents) == 4 and web.requests("/a") == [(None, None)]
