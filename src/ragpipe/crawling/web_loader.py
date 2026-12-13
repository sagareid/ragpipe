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


class WebCrawlerLoader(BaseLoader):
    """Breadth-first crawl from seeds and/or sitemaps, within allowed domains."""

    def __init__(self, config: CrawlingConfig):
        self.config = config
        self.errors: list[str] = []

    def lazy_load(self) -> Iterator[Document]:
        result = asyncio.run(self.acrawl())
        self.errors = result.errors
        yield from result.documents

    async def acrawl(self) -> CrawlResult:
        return await _Crawl(self.config).run()


class _Crawl:
    def __init__(self, cfg: CrawlingConfig):
        self.cfg = cfg
        self.domains = cfg.allowed_domains or sorted(
            {urlsplit(u).hostname for u in [*cfg.seeds, *cfg.sitemaps] if urlsplit(u).hostname})
        self.include = [re.compile(p) for p in cfg.include_patterns]
        self.exclude = [re.compile(p) for p in cfg.exclude_patterns]
        self.queue: asyncio.Queue[tuple[str, int]] = asyncio.Queue()
        self.seen: set[str] = set()
        self.pages_started = 0
        self.docs: list[Document] = []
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
                for url in await collect_sitemap_urls(client, sitemap, self.cfg.max_pages):
                    await self.enqueue(url, 0)
            workers = [asyncio.create_task(self.worker()) for _ in range(self.cfg.concurrency)]
            await self.queue.join()
            for w in workers:
                w.cancel()
            await asyncio.gather(*workers, return_exceptions=True)
        return CrawlResult(finalize_documents(self.docs, "web"), self.errors)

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

    async def process(self, url: str, depth: int) -> None:
        if self.pages_started >= self.cfg.max_pages:
            return
        self.pages_started += 1  # reserve a page slot; released if this is not an HTML page
        resp, error = await self.fetch(url)
        if resp is None:
            self.pages_started -= 1
            self.errors.append(f"{url}: {error}")
            return
        try:
            await self.handle(url, depth, resp)
        finally:
            await resp.aclose()

    async def handle(self, url: str, depth: int, resp: httpx.Response) -> None:
        """Act on a streamed response; only HTML bodies are ever downloaded."""
        if resp.is_redirect:
            self.pages_started -= 1
            location = resp.headers.get("Location")
            if location:
                await self.enqueue(location, depth, base=url)
            return
        if resp.status_code >= 400:
            self.pages_started -= 1
            self.errors.append(f"{url}: HTTP {resp.status_code}")
            return
        content_type = resp.headers.get("Content-Type", "").split(";")[0].strip().lower()
        if content_type not in _HTML_TYPES:
            self.pages_started -= 1
            return
        await resp.aread()
        fetched_at = datetime.now(timezone.utc).isoformat()
        doc, links = extract_page(url, resp.text, fetched_at)
        if doc is not None:
            self.docs.append(doc)
        if depth < self.cfg.max_depth:
            for link in links:
                await self.enqueue(link, depth + 1)

    async def fetch(self, url: str) -> tuple[httpx.Response | None, str]:
        """Send the request with a streamed body; the caller reads or closes it."""
        error = ""
        for attempt in range(self.cfg.retries + 1):
            await self.wait_turn(urlsplit(url).netloc)
            try:
                resp = await self.client.send(self.client.build_request("GET", url), stream=True)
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
