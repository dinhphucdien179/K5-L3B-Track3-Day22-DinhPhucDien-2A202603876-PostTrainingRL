"""S3 · Verifier cho đầu ra JSON có trường net_quantity (bonus, chỉ thư viện chuẩn).

Hợp đồng: sau khi bỏ whitespace hai đầu, toàn bộ text phải là đúng một object JSON có
duy nhất khóa "net_quantity", giá trị là số nguyên JSON (không phải bool, float hay chuỗi)
và bằng answer (str số nguyên chuẩn C0). Mọi trường hợp khác nhận 0.0.

Ba bẫy mà json.loads mặc định để lọt:
  * khóa trùng: '{"net_quantity": 1, "net_quantity": 135}' bị nuốt thành 135;
  * bool: true là int trong Python (True == 1, isinstance(True, int) là True);
  * hằng không hữu hạn: NaN, Infinity được json.loads chấp nhận.
"""

import json
import re

_CANONICAL_INT = re.compile(r"0|-?[1-9][0-9]*")
_KEY = "net_quantity"


class _Rejected(ValueError):
    """Đầu ra JSON vi phạm hợp đồng (khóa trùng, hằng không hữu hạn)."""


def _unique_keys(pairs: list[tuple]) -> dict:
    keys = [key for key, _ in pairs]
    if len(keys) != len(set(keys)):
        raise _Rejected("Khóa JSON bị trùng.")
    return dict(pairs)


def _reject_constant(name: str):
    raise _Rejected(f"Hằng JSON không hữu hạn: {name}")


def parse_net_quantity(text: str) -> int | None:
    """Trả net_quantity nếu text là đúng một object JSON hợp lệ theo hợp đồng, ngược lại None."""
    if not isinstance(text, str):
        return None
    try:
        value = json.loads(text, object_pairs_hook=_unique_keys, parse_constant=_reject_constant)
    except (ValueError, RecursionError):  # cú pháp sai, rác sau JSON, khóa trùng, NaN/Infinity, số quá dài
        return None
    if not isinstance(value, dict) or set(value) != {_KEY}:
        return None
    quantity = value[_KEY]
    if type(quantity) is not int:  # chặn bool, float 135.0, chuỗi "135", null, list
        return None
    return quantity


def verify_json(text: str, answer: str) -> float:
    """Trả 1.0 khi net_quantity đúng bằng answer chuẩn C0, ngược lại 0.0."""
    if not isinstance(answer, str) or _CANONICAL_INT.fullmatch(answer) is None:
        return 0.0
    quantity = parse_net_quantity(text)
    return 1.0 if quantity is not None and str(quantity) == answer else 0.0
