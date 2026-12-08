"""Test S4 với số tính tay: chạy bằng `python -m pytest submission/stretch -q` từ gốc repo.

Batch đồ chơi (giống tests/test_cp2_objectives.py): completion 1 có một token loss -1;
completion 2 có bốn token [1, 1, 1, 5], token cuối bị mask. N = 2, max_completion_length = 4.

  GRPO    = mean(-1/1, (1+1+1)/3)          = mean(-1, 1)      = 0.0
  DAPO    = (-1 + 1 + 1 + 1) / 4            = 2 / 4            = 0.5
  Dr.GRPO = (-1 + 1 + 1 + 1) / (2 · 4)      = 2 / 8            = 0.25

Trọng số mỗi token được giữ: GRPO 1/2 cho token của completion ngắn nhưng chỉ 1/6 cho mỗi
token của completion dài (thiên lệch độ dài); DAPO 1/4 đều nhau nhưng phụ thuộc tổng token
của batch; Dr.GRPO 1/8 cố định.
"""

import pytest

from rlvr.objectives import aggregate_loss, group_advantages
from submission.stretch.objective_variant import dr_grpo_advantages, dr_grpo_loss, token_weights

TOKENS = [[-1], [1, 1, 1, 5]]
MASK = [[1], [1, 1, 1, 0]]


def test_three_aggregations_hand_computed():
    assert aggregate_loss(TOKENS, MASK, "grpo") == 0.0
    assert aggregate_loss(TOKENS, MASK, "dapo") == 0.5
    assert dr_grpo_loss(TOKENS, MASK, 4) == 0.25


def test_token_weights_hand_computed():
    assert token_weights(MASK, "grpo") == [[1 / 2], [1 / 6, 1 / 6, 1 / 6, 0.0]]
    assert token_weights(MASK, "dapo") == [[0.25], [0.25, 0.25, 0.25, 0.0]]
    assert token_weights(MASK, "dr_grpo", 4) == [[0.125], [0.125, 0.125, 0.125, 0.0]]
    for loss_type, extra in (("grpo", ()), ("dapo", ()), ("dr_grpo", (4,))):
        weights = token_weights(MASK, loss_type, *extra)
        weighted = sum(w * x for row_w, row_x in zip(weights, TOKENS) for w, x in zip(row_w, row_x))
        expected = dr_grpo_loss(TOKENS, MASK, 4) if loss_type == "dr_grpo" else aggregate_loss(TOKENS, MASK, loss_type)
        assert weighted == pytest.approx(expected), "Loss gộp = tổng trọng số × loss token."


def test_dr_grpo_advantage_skips_std_scaling():
    assert dr_grpo_advantages([1, 0, 0, 1], 4) == [0.5, -0.5, -0.5, 0.5]
    # Nhóm gần như toàn đúng: std mẫu = 0.5, GRPO khuếch đại advantage gần gấp đôi.
    rewards = [1, 1, 1, 0]
    assert dr_grpo_advantages(rewards, 4) == [0.25, 0.25, 0.25, -0.75]
    grpo, _ = group_advantages(rewards, 4)
    assert grpo == pytest.approx([0.25 / 0.5001] * 3 + [-0.75 / 0.5001])
    assert dr_grpo_advantages([1, 1, 1, 1], 4) == [0.0] * 4


def test_dr_grpo_rejects_bad_input():
    for args in ((TOKENS, MASK, 0), (TOKENS, [[1], [1, 1, 1]], 4), (TOKENS, MASK, 3), ([[True]], [[1]], 4)):
        with pytest.raises(ValueError):
            dr_grpo_loss(*args)
    assert dr_grpo_loss([], [], 4) == 0.0
