"""S4 · Biến thể objective: Dr. GRPO (Liu và cộng sự, 2025, "Understanding R1-Zero-Like Training").

Dr. GRPO sửa hai thiên lệch của GRPO gốc:
  1. Advantage không chia std nhóm: A_i = r_i - mean(r). Nhóm có std nhỏ (gần như toàn đúng
     hoặc toàn sai) không còn bị khuếch đại.
  2. Loss = tổng loss token được giữ / (số completion × max_completion_length). Mẫu số là hằng,
     nên trọng số mỗi token không phụ thuộc độ dài completion chứa nó (GRPO chia cho |o_i|
     làm token của completion dài, kể cả completion dài và sai, bị phạt nhẹ hơn).

Tương ứng loss_type="dr_grpo" và scale_rewards="none" của TRL. Chỉ dùng thư viện chuẩn.
"""

import math

from rlvr.objectives import group_advantages


def _check_batch(per_token, mask, max_completion_length) -> None:
    if type(max_completion_length) is not int or max_completion_length <= 0:
        raise ValueError("max_completion_length phải là int dương.")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token và mask phải là hai list cùng số hàng.")
    for losses, flags in zip(per_token, mask):
        if (not isinstance(losses, list) or not isinstance(flags, list) or len(losses) != len(flags)
                or len(losses) > max_completion_length
                or not all(not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(x) for x in losses)
                or not all(type(flag) is int and flag in (0, 1) for flag in flags)):
            raise ValueError("Mỗi hàng cần loss hữu hạn, mask int 0/1 cùng độ dài, không quá max_completion_length.")


def dr_grpo_advantages(rewards: list[float], G: int) -> list[float]:
    """Advantage của Dr. GRPO: chỉ trừ trung bình nhóm, không chia std."""
    advantages, _ = group_advantages(rewards, G, scale="none")
    return advantages


def dr_grpo_loss(per_token: list[list[float]], mask: list[list[int]], max_completion_length: int) -> float:
    """Tổng loss token mask=1 chia cho (số completion × max_completion_length); batch rỗng trả 0.0."""
    _check_batch(per_token, mask, max_completion_length)
    if not per_token:
        return 0.0
    kept = sum(loss for losses, flags in zip(per_token, mask) for loss, flag in zip(losses, flags) if flag)
    return kept / (len(per_token) * max_completion_length)


def token_weights(mask: list[list[int]], loss_type: str, max_completion_length: int | None = None) -> list[list[float]]:
    """Trọng số mỗi token trong loss gộp, để so ba cách gộp trên cùng một batch.

    grpo: 1 / (N · số token giữ của completion đó); dapo: 1 / tổng token giữ của batch;
    dr_grpo: 1 / (N · max_completion_length). Token mask=0 có trọng số 0.
    """
    rows = len(mask)
    if loss_type == "grpo":
        return [[flag / (rows * sum(flags)) if flag else 0.0 for flag in flags] for flags in mask]
    if loss_type == "dapo":
        total = sum(sum(flags) for flags in mask)
        return [[flag / total if flag else 0.0 for flag in flags] for flags in mask]
    if loss_type == "dr_grpo":
        if type(max_completion_length) is not int or max_completion_length <= 0:
            raise ValueError("dr_grpo cần max_completion_length int dương.")
        return [[flag / (rows * max_completion_length) if flag else 0.0 for flag in flags] for flags in mask]
    raise ValueError("loss_type phải là grpo, dapo hoặc dr_grpo.")
