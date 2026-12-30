from __future__ import annotations

import json
import logging
from typing import Any, ClassVar

import aiohttp

from bot.pikcha_types import PikchaImage

logger = logging.getLogger(__name__)


class _CseApiError(RuntimeError):
    def __init__(self, code: int | None, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"Google CSE error ({code}): {message}")


def parse_google_cse_token(raw_js: str) -> dict[str, str]:
    start = raw_js.rfind("({")
    end = raw_js.rfind("});")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("CSE token JSON block not found in cse.js")
    opts = json.loads(raw_js[start + 1 : end + 1])
    if not isinstance(opts, dict):
        raise ValueError("CSE options payload is not a dict")  # noqa: TRY004
    cse_tok = str(opts.get("cse_token") or "").strip()
    if not cse_tok:
        raise ValueError("Missing cse_token in cse.js")
    cselibv = str(opts.get("cselibVersion") or "").strip()
    raw_exp = opts.get("exp")
    if isinstance(raw_exp, list):
        exp = ",".join(str(value).strip() for value in raw_exp if str(value).strip())
    elif isinstance(raw_exp, str):
        exp = raw_exp.strip()
    else:
        exp = ""
    return {"cse_tok": cse_tok, "cselibv": cselibv, "exp": exp}


def parse_google_cse_jsonp(raw_text: str) -> list[PikchaImage]:
    start = raw_text.find("{")
    end = raw_text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError("Invalid Google CSE JSONP payload")
    data = json.loads(raw_text[start : end + 1])
    if not isinstance(data, dict):
        raise ValueError("Google CSE payload root is not a dict")  # noqa: TRY004
    if isinstance(data.get("error"), dict):
        err = data["error"]
        raw_code = err.get("code")
        code = raw_code if isinstance(raw_code, int) else None
        message = str(err.get("message") or "unknown error")
        raise _CseApiError(code, message)

    images: list[PikchaImage] = []
    seen_urls: set[str] = set()
    for item in data.get("results") or []:
        if not isinstance(item, dict):
            continue
        image_url = str(
            item.get("unescapedUrl") or item.get("url") or item.get("tbUrl") or ""
        ).strip()
        if not image_url.startswith(("http://", "https://")):
            continue
        context_url = str(item.get("originalContextUrl") or "").strip()
        if not context_url.startswith(("http://", "https://")):
            context_url = image_url
        if image_url not in seen_urls:
            seen_urls.add(image_url)
            images.append(PikchaImage(image_url=image_url, context_url=context_url))
    return images


class GoogleImageSearcher:
    CX = "partner-pub-8993703457585266:4862972284"
    CSE_JS_URL = "https://www.google.com/cse/cse.js"
    ELEMENT_URL = "https://cse.google.com/cse/element/v1"
    TOKEN_TTL_SECONDS = 3600.0
    TTL_SECONDS = 300.0
    MAX_CACHE_ENTRIES = 64
    PAGE_SIZE = 20
    HEADERS: ClassVar[dict[str, str]] = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        ),
        "Accept-Language": "ru-RU,ru;q=0.9,en-US;q=0.8",
        "Referer": "https://cse.google.com/",
    }

    def __init__(self, clock: Any) -> None:
        self._clock = clock
        self._session: aiohttp.ClientSession | None = None
        self._cache: dict[tuple[str, int], tuple[float, list[PikchaImage]]] = {}
        self._token_cache: tuple[float, dict[str, str]] | None = None

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10))
        return self._session

    async def _get_token(self, *, force_refresh: bool = False) -> dict[str, str]:
        now = self._clock.now()
        cached = self._token_cache
        if not force_refresh and cached is not None and now - cached[0] < self.TOKEN_TTL_SECONDS:
            return cached[1]
        session = await self._get_session()
        async with session.get(
            self.CSE_JS_URL, params={"cx": self.CX}, headers=self.HEADERS
        ) as response:
            response.raise_for_status()
            token = parse_google_cse_token(await response.text())
        self._token_cache = (self._clock.now(), token)
        return token

    async def _fetch_once(self, query: str, start: int, token: dict[str, str]) -> list[PikchaImage]:
        session = await self._get_session()
        params: dict[str, str] = {
            "rsz": "filtered_cse",
            "num": str(self.PAGE_SIZE),
            "hl": "ru",
            "cselibv": token["cselibv"],
            "cx": self.CX,
            "q": f"{query} -tiktok -instagram",
            "safe": "off",
            "cse_tok": token["cse_tok"],
            "callback": "_",
            "rurl": "",
            "searchtype": "image",
        }
        if token["exp"]:
            params["exp"] = token["exp"]
        if start > 0:
            params["start"] = str(start)
        async with session.get(self.ELEMENT_URL, params=params, headers=self.HEADERS) as response:
            if response.status in (400, 403):
                body_preview = (await response.text())[:200]
                raise _CseApiError(response.status, f"HTTP {response.status}: {body_preview}")
            response.raise_for_status()
            raw_text = await response.text()
        return parse_google_cse_jsonp(raw_text)

    async def _fetch(self, query: str, start: int) -> list[PikchaImage]:
        try:
            token = await self._get_token(force_refresh=False)
            try:
                results = await self._fetch_once(query, start, token)
            except _CseApiError as exc:
                if exc.code in (400, 403) and start == 0:
                    logger.info("Refreshing Google CSE token after %s", exc)
                    token = await self._get_token(force_refresh=True)
                    results = await self._fetch_once(query, start, token)
                elif exc.code == 400 and start > 0:
                    return []
                else:
                    raise
            if not results and start == 0:
                logger.warning("Google CSE returned 0 image results for query=%r", query)
            return results
        except Exception:
            logger.warning(
                "Google CSE request failed for query=%r start=%d",
                query,
                start,
                exc_info=True,
            )
            raise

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
            if results:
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
