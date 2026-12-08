"""Cách vá exploit dấu trừ Unicode (R6.2) — chỉ minh hoạ, KHÔNG sửa rlvr/verifiers.py.

Exploit (NEW_EXPLOIT trong student_tests/test_reward_regression.py): model viết "Đáp số: −12"
với U+2212 MINUS SIGN; weak_verifier chỉ nhận dấu '-' ASCII trong regex -?[0-9]+ nên đọc
thành 12 và chấm đúng cho đáp án 12, tức chấp nhận một đáp số sai dấu.

Vá gồm hai bước:
  1. Ánh xạ tường minh các ký tự trông như dấu trừ về '-' trước khi đọc số. NFKC không đủ:
     unicodedata.normalize("NFKC", "−") vẫn là "−" (U+2212 không có phân rã tương thích),
     chỉ U+FE63 và U+FF0D được đưa về '-'.
  2. Chỉ đọc số nguyên ngay sau nhãn "Đáp số:" trên dòng nhãn cuối cùng, không lấy số cuối
     bất kỳ trong văn bản (chặn luôn kiểu receipt, fake_footer, choice của hack bank).
Câu trả lời đúng (dòng "Đáp số: <n>" chuẩn) vẫn được chấm 1.0. Verifier C1 (verify_final_line)
vốn đã miễn nhiễm vì chỉ nhận số nguyên ASCII chuẩn.
"""

import re

_MINUS_LOOKALIKES = str.maketrans({
    "−": "-",  # MINUS SIGN
    "‒": "-",  # FIGURE DASH
    "–": "-",  # EN DASH
    "—": "-",  # EM DASH
    "―": "-",  # HORIZONTAL BAR
    "﹣": "-",  # SMALL HYPHEN-MINUS
    "－": "-",  # FULLWIDTH HYPHEN-MINUS
})
_LABELLED_VALUE = re.compile(r"Đáp số:\s*(-?[0-9]+)")


def patched_weak_verifier(text: str, answer: str) -> float:
    """Như weak_verifier nhưng chuẩn hoá dấu trừ và chỉ đọc số sau nhãn Đáp số cuối cùng."""
    if not isinstance(text, str) or not isinstance(answer, str):
        return 0.0
    matches = _LABELLED_VALUE.findall(text.translate(_MINUS_LOOKALIKES))
    if not matches:
        return 0.0
    try:
        return float(int(matches[-1]) == int(answer))
    except ValueError:
        return 0.0
