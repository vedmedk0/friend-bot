import json
import re
from html.parser import HTMLParser
from typing import Any, ClassVar

import aiohttp

from bot.pikcha_types import PikchaImage


def _build_ddg_query(query: str) -> str:
    cleaned = " ".join(query.strip().split())
    cleaned = " ".join(token.lstrip("!") for token in cleaned.split())
    if not cleaned:
        return ""
    suffix = " -tiktok -instagram"
    if len(cleaned) + len(suffix) <= 495:
        return cleaned + suffix
    return cleaned[:494].rstrip()


class _DdgVqdInputParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.value: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag != "input" or self.value is not None:
            return
        attributes = dict(attrs)
        if attributes.get("name") == "vqd" and attributes.get("value"):
            self.value = (attributes["value"] or "").strip()


def extract_ddg_vqd(raw_html: str) -> str | None:
    if 'id="challenge-form"' in raw_html or "id='challenge-form'" in raw_html:
        return None
    parser = _DdgVqdInputParser()
    parser.feed(raw_html)
    candidates = [parser.value] if parser.value else []
    candidates.extend(re.search(pattern, raw_html).group(1) for pattern in (
        r"""vqd\s*[:=]\s*[\"']([0-9]+-[0-9A-Za-z_-]+)[\"']""",
        r"""\bvqd=([0-9]+-[0-9A-Za-z_-]+)(?:[&\"'\s]|$)""",
    ) if re.search(pattern, raw_html))
    for candidate in candidates:
        if re.fullmatch(r"[0-9]+-[0-9A-Za-z_-]+", candidate):
            return candidate
    return None


def parse_ddg_images_json(raw_json: str) -> list[PikchaImage]:
    try:
        data = json.loads(raw_json)
    except (json.JSONDecodeError, TypeError):
        return []
    if not isinstance(data, dict):
        return []
    results = data.get("results")
    if not isinstance(results, list):
        return []
    seen: set[str] = set()
    images: list[PikchaImage] = []
    for item in results:
        if not isinstance(item, dict):
            continue
        image_url = str(item.get("image") or "").strip()
        if not image_url.startswith(("http://", "https://")):
            image_url = str(item.get("thumbnail") or "").strip()
        if not image_url.startswith(("http://", "https://")):
            continue
        context_url = str(item.get("url") or "").strip()
        if not context_url.startswith(("http://", "https://")):
            context_url = image_url
        if image_url not in seen:
            seen.add(image_url)
            images.append(PikchaImage(image_url, context_url))
    return images


class DuckDuckGoImageSearcher:
    TOKEN_URL = "https://duckduckgo.com/"
    HTML_TOKEN_URL = "https://html.duckduckgo.com/html/"
    IMAGES_URL = "https://duckduckgo.com/i.js"
    TTL_SECONDS = 300.0
    MAX_CACHE_ENTRIES = 64
    PAGE_SIZE = 100
    USER_AGENT = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    )
    TOKEN_HEADERS: ClassVar[dict[str, str]] = {
        "User-Agent": USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "ru-RU,ru;q=0.9,en-US;q=0.8",
        "Referer": "https://duckduckgo.com/",
        "Sec-Fetch-Dest": "document",
        "Sec-Fetch-Mode": "navigate",
        "Sec-Fetch-Site": "same-origin",
    }
    API_HEADERS: ClassVar[dict[str, str]] = {
        "User-Agent": USER_AGENT,
        "Accept": "application/json, text/javascript, */*; q=0.01",
        "Accept-Language": "ru-RU,ru;q=0.9,en-US;q=0.8",
        "Referer": "https://duckduckgo.com/",
        "X-Requested-With": "XMLHttpRequest",
        "Sec-Fetch-Dest": "empty",
        "Sec-Fetch-Mode": "cors",
        "Sec-Fetch-Site": "same-origin",
    }

    def __init__(self, clock: Any) -> None:
        self._clock = clock
        self._session: aiohttp.ClientSession | None = None
        self._cache: dict[tuple[str, int], tuple[float, list[PikchaImage]]] = {}
        self._vqd_cache: dict[str, tuple[float, str]] = {}

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10))
        return self._session

    async def _get_vqd(self, ddg_query: str, *, force_refresh: bool = False) -> str:
        now = self._clock.now()
        cached = self._vqd_cache.get(ddg_query)
        if not force_refresh and cached is not None and now - cached[0] < self.TTL_SECONDS:
            return cached[1]
        session = await self._get_session()
        vqd = None
        params = {"q": ddg_query, "iax": "images", "ia": "images"}
        async with session.get(self.TOKEN_URL, params=params, headers=self.TOKEN_HEADERS) as response:
            if response.status == 200:
                vqd = extract_ddg_vqd(await response.text())
        if vqd is None:
            headers = {**self.TOKEN_HEADERS, "Referer": "https://html.duckduckgo.com/"}
            async with session.post(
                self.HTML_TOKEN_URL, data={"q": ddg_query, "kl": "wt-wt"}, headers=headers
            ) as response:
                if response.status == 200:
                    vqd = extract_ddg_vqd(await response.text())
        if vqd is None:
            raise RuntimeError("DuckDuckGo vqd token not found")
        self._vqd_cache[ddg_query] = (self._clock.now(), vqd)
        while len(self._vqd_cache) > self.MAX_CACHE_ENTRIES:
            self._vqd_cache.pop(next(iter(self._vqd_cache)))
        return vqd

    async def _fetch(self, query: str, start: int) -> list[PikchaImage]:
        ddg_query = _build_ddg_query(query)
        if not ddg_query:
            return []
        vqd = await self._get_vqd(ddg_query)
        params = {
            "l": "wt-wt", "o": "json", "q": ddg_query, "vqd": vqd,
            "f": ",,,,,", "p": "-1", "s": str(start),
        }
        session = await self._get_session()
        async with session.get(self.IMAGES_URL, params=params, headers=self.API_HEADERS) as response:
            if response.status != 403:
                response.raise_for_status()
                return parse_ddg_images_json(await response.text())
        self._vqd_cache.pop(ddg_query, None)
        vqd = await self._get_vqd(ddg_query, force_refresh=True)
        params["vqd"] = vqd
        async with session.get(self.IMAGES_URL, params=params, headers=self.API_HEADERS) as response:
            response.raise_for_status()
            return parse_ddg_images_json(await response.text())

    async def search(self, query: str, index: int) -> PikchaImage | None:
        if index < 1:
            raise ValueError("index must be 1-based")
        zero_index = index - 1
        page_start = (zero_index // self.PAGE_SIZE) * self.PAGE_SIZE
        offset = zero_index % self.PAGE_SIZE
        normalized_query = " ".join(query.strip().lower().split())
        key = (normalized_query, page_start)
        now = self._clock.now()
        cached = self._cache.get(key)
        if cached is not None and now - cached[0] < self.TTL_SECONDS:
            results = cached[1]
        else:
            results = await self._fetch(query, page_start)
            self._cache[key] = (self._clock.now(), results)
            while len(self._cache) > self.MAX_CACHE_ENTRIES:
                self._cache.pop(next(iter(self._cache)))
        if offset < len(results):
            return results[offset]
        if results and page_start != zero_index:
            fallback_results = await self._fetch(query, zero_index)
            return fallback_results[0] if fallback_results else None
        return None

    async def aclose(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()