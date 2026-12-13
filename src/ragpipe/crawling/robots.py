"""robots.txt checks, cached per origin."""

from __future__ import annotations

from urllib.parse import urlsplit

import httpx
from protego import Protego


class RobotsCache:
    def __init__(self, client: httpx.AsyncClient, user_agent: str):
        self._client = client
        self._user_agent = user_agent
        self._rules: dict[str, Protego | None] = {}

    async def _load(self, origin: str) -> Protego | None:
        try:
            resp = await self._client.get(f"{origin}/robots.txt")
        except httpx.HTTPError:
            return None
        if resp.status_code != 200:
            return None
        return Protego.parse(resp.text)

    async def allowed(self, url: str) -> bool:
        parts = urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        if origin not in self._rules:
            self._rules[origin] = await self._load(origin)
        rules = self._rules[origin]
        return True if rules is None else rules.can_fetch(url, self._user_agent)
