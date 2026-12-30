import json

import pytest

from bot.pikcha import PikchaImage
from bot.pikcha_google import (
    _CseApiError,
    parse_google_cse_jsonp,
    parse_google_cse_token,
)


@pytest.mark.parametrize(
    ("raw_exp", "expected_exp"),
    [([" alpha ", "", "beta"], "alpha,beta"), ("  alpha,beta ", "alpha,beta")],
)
def test_parse_google_cse_token(raw_exp: object, expected_exp: str) -> None:
    options = {"cse_token": " token ", "cselibVersion": " lib ", "exp": raw_exp}
    raw_js = (
        "window.google = window.google || {};\n"
        'x({"unrelated": true});\n'
        f"({json.dumps(options)});"
    )

    assert parse_google_cse_token(raw_js) == {
        "cse_tok": "token",
        "cselibv": "lib",
        "exp": expected_exp,
    }


def test_parse_google_cse_jsonp_extracts_and_deduplicates_images() -> None:
    raw_jsonp = (
        '/*O_o*/\n_({"results": ['
        '{"unescapedUrl": " https://img.example/one ", '
        '"originalContextUrl": "https://site.example/one"},'
        '{"url": "https://img.example/two", "tbUrl": "https://thumb.example/two"},'
        '{"tbUrl": "https://img.example/three"},'
        '{"unescapedUrl": "https://img.example/one", '
        '"originalContextUrl": "https://site.example/duplicate"}'
        "]});"
    )

    assert parse_google_cse_jsonp(raw_jsonp) == [
        PikchaImage("https://img.example/one", "https://site.example/one"),
        PikchaImage("https://img.example/two", "https://img.example/two"),
        PikchaImage("https://img.example/three", "https://img.example/three"),
    ]


def test_parse_google_cse_jsonp_raises_api_error() -> None:
    with pytest.raises(_CseApiError, match="Google CSE error \\(403\\): forbidden") as err:
        parse_google_cse_jsonp('/*O_o*/\n_({"error": {"code": 403, "message": "forbidden"}});')

    assert err.value.code == 403
    assert err.value.message == "forbidden"
