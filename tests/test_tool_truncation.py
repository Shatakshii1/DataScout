import json
from types import SimpleNamespace

from datascout.agent import (
    _tool_result_text,
    MAX_TOOL_RESULT_CHARS,
)


def test_small_response_unchanged():
    payload = {"ticker": "NVDA", "value": 100}

    result = SimpleNamespace(structured_content=payload)

    assert json.loads(_tool_result_text(result)) == payload


def test_large_search_preserves_valid_json():
    payload = [
        {
            "ticker": "NVDA",
            "text": "x" * 1500,
            "citation": "[NVDA FY2025 10-K Item 1A]",
            "rank": i,
        }
        for i in range(10)
    ]

    result = SimpleNamespace(structured_content=payload)

    output = _tool_result_text(result)
    parsed = json.loads(output)

    assert len(output) <= MAX_TOOL_RESULT_CHARS
    assert 0 < len(parsed) < 10
    assert parsed[0]["rank"] == 0
    assert parsed[0]["citation"] == "[NVDA FY2025 10-K Item 1A]"


def test_large_document_preserves_metadata():
    payload = {
        "ticker": "AMD",
        "body": "x" * 20000,
        "citation": "[AMD FY2025 10-K Item 7]",
    }

    result = SimpleNamespace(structured_content=payload)

    output = _tool_result_text(result)
    parsed = json.loads(output)

    assert len(output) <= MAX_TOOL_RESULT_CHARS
    assert parsed["ticker"] == "AMD"
    assert parsed["truncated"] is True
    assert parsed["citation"] == payload["citation"]


def test_oversized_financial_response_is_explicit():
    payload = {
        "rows": [{"value": i} for i in range(2000)]
    }

    result = SimpleNamespace(structured_content=payload)

    output = _tool_result_text(result)
    parsed = json.loads(output)

    assert parsed["truncated"] is True
    assert "error" in parsed