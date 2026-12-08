"""Test S3: chạy bằng `python -m pytest submission/stretch -q` từ gốc repo."""

import json

import pytest

from submission.stretch.json_verifier import parse_net_quantity, verify_json


@pytest.mark.parametrize("text,answer", [
    ('{"net_quantity": 135}', "135"),
    ('  {"net_quantity": -24}\n', "-24"),
    ('{"net_quantity": 0}', "0"),
    ('{\n  "net_quantity": 900\n}', "900"),
])
def test_valid_outputs_accepted(text, answer):
    assert verify_json(text, answer) == 1.0


def test_duplicate_keys_rejected():
    text = '{"net_quantity": 1, "net_quantity": 135}'
    assert json.loads(text) == {"net_quantity": 135}, "json.loads mặc định giữ khóa sau: đây là lỗ hổng."
    assert verify_json(text, "135") == 0.0
    assert verify_json('{"a": {"b": 1, "b": 2}, "net_quantity": 135}', "135") == 0.0


def test_bool_rejected_even_though_true_equals_one():
    assert json.loads('{"net_quantity": true}')["net_quantity"] == 1, "True == 1 trong Python."
    assert verify_json('{"net_quantity": true}', "1") == 0.0
    assert verify_json('{"net_quantity": false}', "0") == 0.0


@pytest.mark.parametrize("text", [
    '{"net_quantity": 134}',            # sai giá trị
    '{"net_quantity": 135.0}',          # float
    '{"net_quantity": 1.35e2}',         # float dạng mũ
    '{"net_quantity": "135"}',          # chuỗi
    '{"net_quantity": null}',
    '{"net_quantity": [135]}',
    '{"net_quantity": NaN}',            # hằng không hữu hạn json.loads vẫn nhận
    '{"net_quantity": Infinity}',
    '{"qty": 135}',                     # thiếu khóa
    '{"net_quantity": 135, "unit": "sp"}',  # khóa thừa
    '[{"net_quantity": 135}]',          # không phải object
    "135",
    '{"net_quantity": 135} Đáp số: 135',    # rác sau JSON
    "Đáp số: 135",
    "",
])
def test_wrong_or_malformed_rejected(text):
    assert verify_json(text, "135") == 0.0


def test_answer_must_be_canonical_and_types_checked():
    assert verify_json('{"net_quantity": 135}', "0135") == 0.0
    assert verify_json('{"net_quantity": 135}', 135) == 0.0
    assert verify_json(None, "135") == 0.0
    assert parse_net_quantity('{"net_quantity": 135}') == 135
