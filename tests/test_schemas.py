from datetime import date

import pytest

from docintel.normalize import iban_ok, luhn_ok, normalize_currency, parse_date, parse_money
from docintel.schemas import EXTRACTION_MODELS, DocType, empty_extraction, strict_json_schema


def walk(node, path=""):
    if isinstance(node, dict):
        yield path, node
        for k, v in node.items():
            yield from walk(v, f"{path}/{k}")
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from walk(v, f"{path}/{i}")


@pytest.mark.parametrize("doc_type", list(EXTRACTION_MODELS))
def test_strict_schema_meets_structured_output_rules(doc_type):
    schema = strict_json_schema(EXTRACTION_MODELS[doc_type])
    for path, node in walk(schema):
        assert "$ref" not in node, f"unresolved $ref at {path}"
        assert "$defs" not in node
        if node.get("type") == "object":
            assert node["additionalProperties"] is False, path
            assert node["required"] == list(node["properties"]), (
                f"every key must be required at {path}"
            )


def test_nullable_values_are_expressed_as_null_unions():
    schema = strict_json_schema(EXTRACTION_MODELS[DocType.invoice])
    value = schema["properties"]["fields"]["properties"]["total"]["properties"]["value"]
    assert {"type": "null"} in value["anyOf"]


@pytest.mark.parametrize("doc_type", list(EXTRACTION_MODELS))
def test_empty_extraction_is_schema_valid(doc_type):
    EXTRACTION_MODELS[doc_type].model_validate(empty_extraction(doc_type))


def test_confidence_bounds_are_enforced_by_the_validator():
    bad = empty_extraction(DocType.receipt)
    bad["fields"]["total"] = {"value": "9.99", "confidence": 1.7}
    with pytest.raises(ValueError):
        EXTRACTION_MODELS[DocType.receipt].model_validate(bad)


def test_extra_keys_are_rejected_in_strict_schema_json():
    bad = empty_extraction(DocType.id_card)
    bad["surprise"] = 1
    schema = strict_json_schema(EXTRACTION_MODELS[DocType.id_card])
    assert schema["additionalProperties"] is False
    assert "surprise" not in schema["properties"]


@pytest.mark.parametrize(
    "text,expected",
    [
        ("1,284.50", "1284.50"),
        ("EUR 1.284,50", "1284.50"),
        ("$12", "12"),
        ("12,5", "12.5"),
        ("1,000", "1000"),
        ("-45.10", "-45.10"),
    ],
)
def test_parse_money(text, expected):
    assert str(parse_money(text)) == expected


def test_parse_money_rejects_text():
    assert parse_money("n/a") is None and parse_money(None) is None


@pytest.mark.parametrize(
    "text", ["14 Mar 2026", "2026-03-14", "14/03/2026", "March 14, 2026", "14.03.2026"]
)
def test_parse_date_formats(text):
    assert parse_date(text) == date(2026, 3, 14)


def test_currency_and_checksums():
    assert (
        normalize_currency("€") == "EUR"
        and normalize_currency("usd") == "USD"
        and normalize_currency("XYZ") is None
    )
    assert iban_ok("DE89 3704 0044 0532 0130 00") and not iban_ok("DE89 3704 0044 0532 0130 01")
    assert luhn_ok("4242 4242 4242 4242") and not luhn_ok("4242 4242 4242 4241")
