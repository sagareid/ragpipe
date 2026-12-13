"""sitemap.xml / sitemap index parsing (plain XML; .gz not supported)."""

from __future__ import annotations

import xml.etree.ElementTree as ET

import httpx

_MAX_INDEX_DEPTH = 3


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def parse_sitemap(xml: str) -> tuple[list[str], list[str]]:
    root = ET.fromstring(xml.strip())
    pages, children = [], []
    for entry in root:
        loc = next((el.text.strip() for el in entry if _local(el.tag) == "loc" and el.text), None)
        if not loc:
            continue
        (children if _local(entry.tag) == "sitemap" else pages).append(loc)
    return pages, children


async def collect_sitemap_urls(client: httpx.AsyncClient, url: str, limit: int) -> list[str]:
    pages: list[str] = []
    level = [url]
    for _ in range(_MAX_INDEX_DEPTH):
        next_level: list[str] = []
        for sitemap_url in level:
            try:
                resp = await client.get(sitemap_url)
                resp.raise_for_status()
                found, children = parse_sitemap(resp.text)
            except (httpx.HTTPError, ET.ParseError):
                continue
            pages.extend(found)
            next_level.extend(children)
            if len(pages) >= limit:
                return pages[:limit]
        if not next_level:
            break
        level = next_level
    return pages[:limit]
