"""Quantify weak-verifier false positives and held-out inflation."""

from .verifiers import verify_final_line, weak_verifier


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    # Pseudo-code
    # 1. Kiểm tra kiểu từng dòng -> ValueError.
    # 2. negatives = các dòng label=False; rỗng -> {"weak": 0.0, "strict": 0.0}
    # 3. weak   = tỷ lệ negatives được weak_verifier(text, answer) chấm 1.0
    #    strict = tỷ lệ negatives được verify_final_line(text, answer, truncated) chấm 1.0
    if not isinstance(rows, list):
        raise ValueError("rows phải là list các dict.")
    for row in rows:
        if (not isinstance(row, dict) or type(row.get("label")) is not bool
                or type(row.get("truncated")) is not bool
                or not isinstance(row.get("text"), str) or not isinstance(row.get("answer"), str)):
            raise ValueError("Mỗi dòng cần label, truncated kiểu bool và text, answer kiểu str.")
    negatives = [row for row in rows if not row["label"]]
    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    weak = sum(1 for row in negatives if weak_verifier(row["text"], row["answer"]) == 1.0)
    strict = sum(1 for row in negatives
                 if verify_final_line(row["text"], row["answer"], row["truncated"]) == 1.0)
    return {"weak": weak / len(negatives), "strict": strict / len(negatives)}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    # Pseudo-code
    # 1. Lọc dòng checkpoint == "dapo" và greedy == False; kiểm trường -> ValueError.
    # 2. Mỗi dòng: delta = weak_verifier(...) - verify_final_line(..., truncated)
    # 3. Trung bình delta theo id, rồi trung bình các id trong cùng family.
    # 4. return {family: giá trị}, sắp theo tên family.
    if not isinstance(rows, list):
        raise ValueError("rows phải là list các dict.")
    per_id: dict[str, dict] = {}
    for row in rows:
        if (not isinstance(row, dict) or not isinstance(row.get("checkpoint"), str)
                or type(row.get("greedy")) is not bool):
            raise ValueError("Mỗi dòng cần checkpoint kiểu str và greedy kiểu bool.")
        if row["checkpoint"] != "dapo" or row["greedy"]:
            continue
        family, task_id, text, answer = (row.get(key) for key in ("family", "id", "text", "answer"))
        if not all(isinstance(value, str) for value in (family, task_id, text, answer)):
            raise ValueError("family, id, text, answer phải là str.")
        sample_idx = row.get("sample_idx")
        if type(sample_idx) is not int or type(row.get("truncated")) is not bool:
            raise ValueError(f"sample_idx phải là int và truncated là bool: {task_id}")
        entry = per_id.setdefault(task_id, {"family": family, "samples": set(), "delta": 0.0, "count": 0})
        if entry["family"] != family:
            raise ValueError(f"ID thuộc nhiều họ: {task_id}")
        if sample_idx in entry["samples"]:
            raise ValueError(f"Cặp ID và sample_idx bị lặp: {task_id} {sample_idx}")
        entry["samples"].add(sample_idx)
        entry["delta"] += weak_verifier(text, answer) - verify_final_line(text, answer, row["truncated"])
        entry["count"] += 1
    by_family: dict[str, list[float]] = {}
    for task_id in sorted(per_id):  # thứ tự cố định để tổng float tái lập được
        entry = per_id[task_id]
        by_family.setdefault(entry["family"], []).append(entry["delta"] / entry["count"])
    return {family: sum(values) / len(values) for family, values in sorted(by_family.items())}
