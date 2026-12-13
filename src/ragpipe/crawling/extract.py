"""Main-content extraction and link discovery for one HTML page."""

from __future__ import annotations

import trafilatura
from bs4 import BeautifulSoup
from langchain_core.documents import Document

from ragpipe.crawling.urls import normalize_url


def extract_links(url: str, html: str) -> list[str]:
    links: list[str] = []
    for a in BeautifulSoup(html, "lxml").find_all("a", href=True):
        link = normalize_url(a["href"], base=url)
        if link and link not in links:
            links.append(link)
    return links


def extract_page(url: str, html: str, fetched_at: str) -> tuple[Document | None, list[str]]:
    links = extract_links(url, html)
    text = trafilatura.extract(html, url=url, include_comments=False)
    if not text or not text.strip():
        return None, links
    meta = trafilatura.extract_metadata(html)
    title = (meta.title if meta and meta.title else None) or url
    doc = Document(page_content=text, metadata={
        "source": url, "url": url, "title": title, "fetched_at": fetched_at})
    return doc, links
