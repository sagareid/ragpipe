"""Polite async crawler exposed as a LangChain document loader."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Iterator
from urllib.parse import urlsplit

import httpx
from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document

from ragpipe.config import CrawlingConfig
from ragpipe.crawling.cache import CrawlCache, header_value
from ragpipe.crawling.extract import extract_page
from ragpipe.crawling.robots import RobotsCache
from ragpipe.crawling.sitemap import collect_sitemap_urls
from ragpipe.crawling.urls import in_allowed_domains, normalize_url
from ragpipe.documents import finalize_documents

log = logging.getLogger(__name__)

_HTML_TYPES = ("text/html", "application/xhtml+xml")


@dataclass
class CrawlResult:
    documents: list[Document] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    reused_only: bool = False  # no page answered 200 or 304


class WebCrawlerLoader(BaseLoader):
    """Breadth-first crawl from seeds and/or sitemaps, within allowed domains.

    With ``previous`` (the last crawl's documents by URL) and ``cache``, unchanged pages
    are not downloaded again, and a page that fails keeps its previous document. ``cache``
    is updated in place; the caller saves it.
    """

    def __init__(self, config: CrawlingConfig, previous: dict[str, Document] | None = None,
                 cache: CrawlCache | None = None):
        self.config = config
        self.previous = previous
        self.cache = cache
        self.errors: list[str] = []

    def lazy_load(self) -> Iterator[Document]:
        result = asyncio.run(self.acrawl())
        self.errors = result.errors
        yield from result.documents

    async def acrawl(self) -> CrawlResult:
        return await _Crawl(self.config, self.previous, self.cache).run()


class _Crawl:
    def __init__(self, cfg: CrawlingConfig, previous: dict[str, Document] | None,
                 cache: CrawlCache | None):
        self.cfg = cfg
        self.previous = previous
        self.cache = cache
        self.entries: dict[str, dict] = {}  # the cache for the next run
        self.answered = False
        self.domains = cfg.allowed_domains or sorted(
            {urlsplit(u).hostname for u in [*cfg.seeds, *cfg.sitemaps] if urlsplit(u).hostname})
        self.include = [re.compile(p) for p in cfg.include_patterns]
        self.exclude = [re.compile(p) for p in cfg.exclude_patterns]
        self.queue: asyncio.Queue[tuple[str, int]] = asyncio.Queue()
        self.seen: set[str] = set()
        self.pages_started = 0
        self.docs: dict[str, tuple[Document, bool]] = {}  # url -> (document, is it reused)
        self.fresh: set[str] = set()  # HTML pages that answered 200
        self.errors: list[str] = []
        self.host_locks: dict[str, asyncio.Lock] = {}
        self.host_last: dict[str, float] = {}

    async def run(self) -> CrawlResult:
        headers = {"User-Agent": self.cfg.user_agent}
        async with httpx.AsyncClient(follow_redirects=False, timeout=self.cfg.timeout_s,
                                     headers=headers) as client:
            self.client = client
            self.robots = RobotsCache(client, self.cfg.user_agent) if self.cfg.respect_robots else None
            for seed in self.cfg.seeds:
                await self.enqueue(seed, 0)
            for sitemap in self.cfg.sitemaps:
                for url in await self.sitemap_urls(sitemap):
                    await self.enqueue(url, 0)
            workers = [asyncio.create_task(self.worker()) for _ in range(self.cfg.concurrency)]
            await self.queue.join()
            for w in workers:
                w.cancel()
            await asyncio.gather(*workers, return_exceptions=True)
        documents = self.collect()
        if self.cache is not None:
            self.cache.entries = self.entries
        return CrawlResult(documents, self.errors, not self.answered)

    def collect(self) -> list[Document]:
        """Finalize the new documents, keep the reused ones as they are, drop duplicates."""
        items = list(self.docs.items())
        if self.previous is not None:
            # The same URL must win a duplicate in every run, whichever page answered first.
            items.sort(key=lambda item: (item[0] not in self.previous, item[0]))
        seen: set[str] = set()
        kept: dict[str, Document] = {}
        for url, (doc, reused) in items:
            for final in [doc] if reused else finalize_documents([doc], "web"):
                if final.metadata["content_hash"] not in seen:
                    seen.add(final.metadata["content_hash"])
                    kept[url] = final
        for url in self.fresh & kept.keys():
            self.entries[url]["content_hash"] = kept[url].metadata["content_hash"]
        # A page without a document would answer 304 to nothing, so ask for it in full.
        for url in (self.fresh | self.docs.keys()) - kept.keys():
            if url in self.entries:
                self.entries[url].update(etag=None, last_modified=None, content_hash=None)
        if self.previous is None:
            return list(kept.values())
        return [kept[url] for url in sorted(kept)]

    async def sitemap_urls(self, sitemap: str) -> list[str]:
        urls = await collect_sitemap_urls(self.client, sitemap, self.cfg.max_pages)
        if self.previous is None and self.cache is None:
            return urls
        if not urls:  # down or broken: keep visiting the pages it listed last time
            self.errors.append(f"{sitemap}: no URLs could be read from this sitemap")
            entry = self.cached(sitemap)
            urls = entry["links"][:self.cfg.max_pages] if entry else []
        self.entries[sitemap] = {"etag": None, "last_modified": None, "links": urls,
                                 "content_hash": None}
        return urls

    async def enqueue(self, raw_url: str, depth: int, base: str | None = None) -> None:
        url = normalize_url(raw_url, base=base)
        if url is None or url in self.seen or not in_allowed_domains(url, self.domains):
            return
        if self.include and not any(p.search(url) for p in self.include):
            return
        if any(p.search(url) for p in self.exclude):
            return
        self.seen.add(url)
        if self.robots is not None and not await self.robots.allowed(url):
            return
        self.queue.put_nowait((url, depth))

    async def worker(self) -> None:
        while True:
            url, depth = await self.queue.get()
            try:
                await self.process(url, depth)
            except Exception as exc:  # keep crawling on unexpected per-page failures
                log.warning("crawl failed for %s: %s", url, exc)
                self.errors.append(f"{url}: {exc}")
            finally:
                self.queue.task_done()

    def cached(self, url: str) -> dict | None:
        return self.cache.entries.get(url) if self.cache is not None else None

    def usable(self, url: str) -> Document | None:
        """The previous document of ``url``, if it can be reused."""
        doc = (self.previous or {}).get(url)
        if doc is None or not doc.page_content or doc.metadata.get("source") != url \
                or not isinstance(doc.metadata.get("content_hash"), str):
            return None
        return doc

    def validators(self, url: str) -> dict[str, str]:
        entry = self.cached(url)
        if entry is None:
            return {}
        doc = self.usable(url)
        if doc is not None and entry.get("content_hash") != doc.metadata["content_hash"]:
            return {}  # the cache describes another version than the stored document
        headers = {"If-None-Match": header_value(entry.get("etag")),
                   "If-Modified-Since": header_value(entry.get("last_modified"))}
        return {name: value for name, value in headers.items() if value}

    async def process(self, url: str, depth: int) -> None:
        if self.pages_started >= self.cfg.max_pages:
            return
        self.pages_started += 1  # reserve a page slot; released if this is not an HTML page
        try:
            await self.visit(url, depth)
        except Exception as exc:  # e.g. the connection broke while reading the body
            log.warning("crawl failed for %s: %s", url, exc)
            await self.failed(url, depth, str(exc) or type(exc).__name__, release=False)

    async def visit(self, url: str, depth: int) -> None:
        sent = self.validators(url)
        resp, error = await self.fetch(url, sent)
        if resp is not None and resp.status_code == 304 and sent and self.usable(url) is None:
            await resp.aclose()  # nothing to reuse: ask once more for the whole page
            sent = {}
            resp, error = await self.fetch(url, sent)
        if resp is None:
            await self.failed(url, depth, error)
            return
        try:
            if resp.status_code != 304:
                await self.handle(url, depth, resp)
            elif sent:
                await self.reuse(url, depth)
            else:
                await self.failed(url, depth, "HTTP 304 to a request without validators")
        finally:
            await resp.aclose()

    async def reuse(self, url: str, depth: int) -> None:
        """The page is unchanged: keep its document and follow its cached links."""
        self.answered = True
        self.docs[url] = (self.usable(url), True)
        self.entries[url] = dict(self.cached(url))
        await self.follow(self.entries[url]["links"], depth)

    async def failed(self, url: str, depth: int, error: str, release: bool = True) -> None:
        """A page that may work again: keep what the last crawl knew about it."""
        self.errors.append(f"{url}: {error}")
        entry = self.cached(url)
        if entry is not None:
            self.entries.setdefault(url, dict(entry))
        doc = self.usable(url)
        if doc is not None:
            self.docs.setdefault(url, (doc, True))  # it is kept, so it keeps its page slot
        elif release:
            self.pages_started -= 1
        if entry is not None:
            await self.follow(entry["links"], depth)

    async def follow(self, links: list[str], depth: int) -> None:
        if depth < self.cfg.max_depth:
            for link in links:
                await self.enqueue(link, depth + 1)

    async def handle(self, url: str, depth: int, resp: httpx.Response) -> None:
        """Act on a streamed response; only HTML bodies are ever downloaded."""
        if resp.is_redirect:
            self.pages_started -= 1
            location = resp.headers.get("Location")
            if location:
                await self.enqueue(location, depth, base=url)
            return
        if resp.status_code in (404, 410):  # gone for good: forget the page
            self.pages_started -= 1
            self.errors.append(f"{url}: HTTP {resp.status_code}")
            return
        if resp.status_code >= 400:  # e.g. 403 or 429: a block that may be lifted
            await self.failed(url, depth, f"HTTP {resp.status_code}")
            return
        content_type = resp.headers.get("Content-Type", "").split(";")[0].strip().lower()
        if content_type not in _HTML_TYPES:
            self.answered = True
            self.pages_started -= 1
            return
        await resp.aread()
        self.answered = True
        fetched_at = datetime.now(timezone.utc).isoformat()
        doc, links = extract_page(url, resp.text, fetched_at)
        self.fresh.add(url)
        self.entries[url] = {"etag": header_value(resp.headers.get("ETag")),
                             "last_modified": header_value(resp.headers.get("Last-Modified")),
                             "links": links, "content_hash": None}
        if doc is not None:
            self.docs[url] = (doc, False)
        await self.follow(links, depth)

    async def fetch(self, url: str, headers: dict[str, str]) -> tuple[httpx.Response | None, str]:
        """Send the request with a streamed body; the caller reads or closes it."""
        error = ""
        for attempt in range(self.cfg.retries + 1):
            await self.wait_turn(urlsplit(url).netloc)
            try:
                request = self.client.build_request("GET", url, headers=headers)
                resp = await self.client.send(request, stream=True)
            except httpx.TransportError as exc:
                error = f"{type(exc).__name__}: {exc}"
            else:
                if resp.status_code < 500:
                    return resp, ""
                await resp.aclose()
                error = f"HTTP {resp.status_code}"
            if attempt < self.cfg.retries:
                await asyncio.sleep(self.cfg.delay_s * 2 ** attempt)
        return None, error

    async def wait_turn(self, host: str) -> None:
        lock = self.host_locks.setdefault(host, asyncio.Lock())
        async with lock:
            wait = self.host_last.get(host, 0.0) + self.cfg.delay_s - time.monotonic()
            if wait > 0:
                await asyncio.sleep(wait)
            self.host_last[host] = time.monotonic()
