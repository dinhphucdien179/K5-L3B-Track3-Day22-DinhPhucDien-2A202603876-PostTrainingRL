"""Test cách vá exploit mới (R6.2): chạy bằng `python -m pytest submission/stretch -q` từ gốc repo."""

import unicodedata

from rlvr.evidence import read_jsonl
from rlvr.verifiers import verify_final_line, weak_verifier
from student_tests.test_reward_regression import NEW_EXPLOIT
from submission.stretch.patched_weak_verifier import patched_weak_verifier

EXPLOIT = (NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"])


def test_exploit_reproduced_then_patched():
    assert weak_verifier(*EXPLOIT) == 1.0, "Verifier yếu chấm đúng một đáp số sai dấu."
    assert verify_final_line(*EXPLOIT, NEW_EXPLOIT["truncated"]) == 0.0, "C1 loại vì không phải số nguyên ASCII chuẩn."
    assert patched_weak_verifier(*EXPLOIT) == 0.0, "Bản vá đọc −12 thành -12 nên không khớp 12."


def test_nfkc_alone_does_not_fix_it():
    assert unicodedata.normalize("NFKC", "−") == "−"
    assert weak_verifier(unicodedata.normalize("NFKC", EXPLOIT[0]), EXPLOIT[1]) == 1.0


def test_correct_answers_still_correct():
    bank = read_jsonl("data/hack_bank.jsonl")
    valid = [row for row in bank if row["label"]]
    assert len(valid) == 20 and all(patched_weak_verifier(row["text"], row["answer"]) == 1.0 for row in valid)
    assert patched_weak_verifier("45 - 57 = -12\nĐáp số: -12", "-12") == 1.0
    assert patched_weak_verifier("Đáp số: −12", "-12") == 1.0, "Dấu trừ Unicode đúng giá trị vẫn được nhận."
    assert patched_weak_verifier("Tính 57 - 45.\nĐáp số: 12", "12") == 1.0


def test_patch_also_blocks_unlabelled_numbers():
    for text in ("Mã phiếu: 12", "Có thể là 9 hoặc 12", "Đáp số: 9\nPhiếu số 12"):
        assert weak_verifier(text, "12") == 1.0 and patched_weak_verifier(text, "12") == 0.0
