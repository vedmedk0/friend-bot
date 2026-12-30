from __future__ import annotations

from html.parser import HTMLParser
from typing import Any, ClassVar
from urllib.parse import parse_qs, urlsplit

import aiohttp

from bot.pikcha_types import PikchaImage


class _GoogleResultParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.images: list[PikchaImage] = []
        self._seen_docids: set[str] = set()
        self._seen_urls: set[str] = set()
        self.tile_div_depth = 0
        self.wrapper_div_depth = 0
        self.docid = ""
        self.lpage = ""
        self.full_url = ""
        self.imgref_url = ""
        self.fallback_page_url = ""
        self.thumb_url = ""

    def _start_tile(self, attrs: dict[str, str | None]) -> None:
        self.tile_div_depth = 1
        self.wrapper_div_depth = int("data-img-wrapper" in attrs)
        self.docid = (attrs.get("data-docid") or "").strip()
        self.lpage = (attrs.get("data-lpage") or "").strip()
        self.full_url = ""
        self.imgref_url = ""
        self.fallback_page_url = ""
        self.thumb_url = ""

    def _finish_tile(self) -> None:
        image_url = self.full_url or self.thumb_url
        if not image_url.startswith(("http://", "https://")):
            return self._reset_tile()
        context_url = self.lpage or self.imgref_url or self.fallback_page_url
        if not context_url.startswith(("http://", "https://")):
            context_url = image_url
        if (self.docid and self.docid in self._seen_docids) or image_url in self._seen_urls:
            return self._reset_tile()
        if self.docid:
            self._seen_docids.add(self.docid)
        self._seen_urls.add(image_url)
        self.images.append(PikchaImage(image_url, context_url))
        self._reset_tile()

    def _reset_tile(self) -> None:
        self.tile_div_depth = 0
        self.wrapper_div_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        if tag == "div":
            if attributes.get("data-attrid") == "images universal":
                if self.tile_div_depth > 0:
                    self._finish_tile()
                self._start_tile(attributes)
            elif self.tile_div_depth > 0:
                self.tile_div_depth += 1
                if self.wrapper_div_depth > 0:
                    self.wrapper_div_depth += 1
                if "data-img-wrapper" in attributes:
                    self.wrapper_div_depth = 1
            return
        if self.tile_div_depth == 0:
            return
        if tag == "a":
            href = attributes.get("href") or ""
            if (
                "LGWUSd" in (attributes.get("class") or "").split()
                and href.startswith(("http://", "https://"))
            ):
                self.fallback_page_url = href
            try:
                parsed_href = urlsplit(href)
            except ValueError:
                return
            if parsed_href.path == "/imgres":
                query = parse_qs(parsed_href.query)
                imgurl = (query.get("imgurl") or [""])[0].strip()
                imgrefurl = (query.get("imgrefurl") or [""])[0].strip()
                if imgurl.startswith(("http://", "https://")):
                    self.full_url = imgurl
                if imgrefurl.startswith(("http://", "https://")):
                    self.imgref_url = imgrefurl
        elif tag == "img" and (
            self.wrapper_div_depth > 0
            or "HsbbGb" in (attributes.get("class") or "").split()
        ):
            src = (attributes.get("src") or "").strip()
            if src.startswith(("http://", "https://")):
                self.thumb_url = src

    def handle_endtag(self, tag: str) -> None:
        if tag != "div" or self.tile_div_depth == 0:
            return
        if self.wrapper_div_depth > 0:
            self.wrapper_div_depth -= 1
        self.tile_div_depth -= 1
        if self.tile_div_depth == 0:
            self._finish_tile()


def parse_google_images_html(raw_html: str) -> list[PikchaImage]:
    parser = _GoogleResultParser()
    parser.feed(raw_html)
    if parser.tile_div_depth > 0:
        parser._finish_tile()
    return parser.images


class GoogleImageSearcher:
    URL = "https://www.google.com/search"
    TTL_SECONDS = 300.0
    MAX_CACHE_ENTRIES = 64
    PAGE_SIZE = 20
    HEADERS: ClassVar[dict[str, str]] = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        ),
        "Referer": "https://www.google.com/",
        "Accept-Language": "ru-RU,ru;q=0.9,en-US;q=0.8",
        "Cookie": "SOCS=CAISHAgBEhJnd3NfMjAyNDAxMDEtMF9SQzIaAmVuIAEaBgiA_LyuBg",
    }

    def __init__(self, clock: Any) -> None:
        self._clock = clock
        self._session: aiohttp.ClientSession | None = None
        self._cache: dict[tuple[str, int], tuple[float, list[PikchaImage]]] = {}

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10))
        return self._session

    async def _fetch(self, query: str, start: int) -> list[PikchaImage]:
        session = await self._get_session()
        params = {
            "q": f"{query} -tiktok -instagram",
            "udm": "2",
            "safe": "off",
            "hl": "ru",
        }
        if start > 0:
            params["start"] = str(start)
        async with session.get(self.URL, params=params, headers=self.HEADERS) as response:
            response.raise_for_status()
            return parse_google_images_html(await response.text())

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
            self._cache[key] = (now, results)
            while len(self._cache) > self.MAX_CACHE_ENTRIES:
                self._cache.pop(next(iter(self._cache)))
        if offset < len(results):
            return results[offset]
        if results and page_start != zero_index:
            fallback = await self._fetch(query, zero_index)
            return fallback[0] if fallback else None
        return None

    async def aclose(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()
