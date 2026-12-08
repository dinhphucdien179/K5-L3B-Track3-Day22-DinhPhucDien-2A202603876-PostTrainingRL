"""Split tasks and calibrate offline group sampling."""

import json
import math

from .prompting import prompt_hash

_DIGITS = "0123456789"
_SPACES = " \t\n\r\f\v"
_PRECEDENCE = {"+": 1, "-": 1, "*": 2}
_SPLITS = ("train_pool", "dev", "heldout")
_SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}


def _nonempty_str(value) -> bool:
    return isinstance(value, str) and value != ""


def _finite_real(value) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return isinstance(value, int) or math.isfinite(value)


def _reduce(operands: list[str], op: str) -> None:
    right = operands.pop()
    left = operands.pop()
    if op != "-" and right < left:
        left, right = right, left
    operands.append(f"({left}{op}{right})")


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    # Pseudo-code
    # 1. Kiểm tra kiểu: không phải str -> TypeError.
    # 2. Parse expr thành cây (tự viết parser, hoặc dùng ast.parse(mode="eval") rồi
    #    chỉ cho phép: số nguyên, dấu trừ một ngôi trước số, +, -, *). Sai -> ValueError.
    # 3. canonical(node):
    #        lá số   -> str(int(giá trị))
    #        nút op  -> left, right = canonical(con trái), canonical(con phải)
    #                   nếu op là + hoặc *: sắp (left, right) theo thứ tự từ điển
    #                   trả "(" + left + op + right + ")"
    # 4. return canonical(gốc)
    if not isinstance(expr, str):
        raise TypeError("expr phải là str.")
    # Shunting-yard một lượt, không đệ quy: mỗi lần rút gọn một nút nhị phân thì
    # ghép luôn chuỗi chuẩn hóa của nút đó (cây không cần dựng tường minh).
    operands: list[str] = []
    operators: list[str] = []
    expect_operand = True
    i, size = 0, len(expr)
    while i < size:
        char = expr[i]
        if char in _SPACES:
            i += 1
        elif expect_operand:
            if char == "(":
                operators.append(char)
                i += 1
                continue
            # Dấu âm chỉ hợp lệ khi dính liền literal: "-3" được, "- 3", "-(3)", "+3" thì không.
            start = i + 1 if char == "-" else i
            end = start
            while end < size and expr[end] in _DIGITS:
                end += 1
            if end == start:
                raise ValueError(f"Thiếu literal số nguyên ở vị trí {i}: {expr!r}")
            operands.append(str(int(expr[i:end])))
            expect_operand = False
            i = end
        elif char == ")":
            while operators and operators[-1] != "(":
                _reduce(operands, operators.pop())
            if not operators:
                raise ValueError(f"Ngoặc đóng không có ngoặc mở: {expr!r}")
            operators.pop()
            i += 1
        elif char in _PRECEDENCE:
            while operators and operators[-1] != "(" and _PRECEDENCE[operators[-1]] >= _PRECEDENCE[char]:
                _reduce(operands, operators.pop())
            operators.append(char)
            expect_operand = True
            i += 1
        else:
            raise ValueError(f"Ký tự hoặc toán tử ngoài miền ở vị trí {i}: {expr!r}")
    if expect_operand:
        raise ValueError(f"Biểu thức rỗng hoặc thiếu toán hạng: {expr!r}")
    while operators:
        op = operators.pop()
        if op == "(":
            raise ValueError(f"Thiếu ngoặc đóng: {expr!r}")
        _reduce(operands, op)
    return operands[0]


def _valid_message(message) -> bool:
    return (isinstance(message, dict) and isinstance(message.get("content"), str)
            and ("role" not in message or isinstance(message["role"], str)))


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    # Pseudo-code
    # 1. Kiểm tra từng dòng (id, family, expr, prompt, split) -> ValueError nếu sai.
    # 2. Duyệt rows theo id tăng dần (quy tắc tie-break khi trùng id: xem docstring).
    # 3. Giữ ba tập đã thấy: id, prompt_hash(prompt) (import từ rlvr.prompting),
    #    expr_fingerprint(expr). Trùng bất kỳ tập nào -> bỏ dòng.
    # 4. split = "heldout" nếu family thuộc heldout_families, ngược lại dùng split
    #    gốc (phải là train_pool hoặc dev).
    # 5. return {"train_pool": [...], "dev": [...], "heldout": [...]}
    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows phải là list các dict.")
    if (not isinstance(heldout_families, (list, tuple, set, frozenset))
            or not all(isinstance(family, str) for family in heldout_families)):
        raise ValueError("heldout_families phải là dãy tên họ kiểu str.")
    heldout = frozenset(heldout_families)
    entries = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        task_id, family, expr, prompt, split = (row.get(key) for key in ("id", "family", "expr", "prompt", "split"))
        if not _nonempty_str(task_id) or not _nonempty_str(family):
            raise ValueError(f"id và family phải là str khác rỗng: {task_id!r}")
        if not isinstance(expr, str):
            raise ValueError(f"expr phải là chuỗi biểu thức: {task_id}")
        if not isinstance(prompt, list) or not all(_valid_message(message) for message in prompt):
            raise ValueError(f"prompt phải là danh sách message: {task_id}")
        if not isinstance(split, str) or split not in _SPLITS:
            raise ValueError(f"split không hợp lệ: {task_id}")
        if family in heldout:
            effective = "heldout"
        elif split == "heldout":
            raise ValueError(f"Họ {family} không thuộc held-out nên phải là train_pool hoặc dev: {task_id}")
        else:
            effective = split
        try:
            digest = prompt_hash(prompt)
            canonical = json.dumps(row, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Dòng không chuẩn hóa được thành JSON: {task_id}") from error
        entries.append(((task_id, _SPLIT_PRIORITY[effective], canonical), effective, digest,
                        expr_fingerprint(expr), row))
    entries.sort(key=lambda entry: entry[0])
    splits = {name: [] for name in _SPLITS}
    seen_ids, seen_prompts, seen_fingerprints = set(), set(), set()
    for (task_id, _, _), effective, digest, fingerprint, row in entries:
        if task_id in seen_ids or digest in seen_prompts or fingerprint in seen_fingerprints:
            continue
        seen_ids.add(task_id)
        seen_prompts.add(digest)
        seen_fingerprints.add(fingerprint)
        splits[effective].append(row)
    return splits


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    # Pseudo-code
    # 1. Kiểm tra miền của p và G -> ValueError.
    # 2. return P(cả G mẫu đúng) + P(cả G mẫu sai)
    if not _finite_real(p) or not 0 <= p <= 1:
        raise ValueError("p phải là số hữu hạn trong [0, 1].")
    if type(G) is not int or G < 1:
        raise ValueError("G phải là int ít nhất 1.")
    if p == 0 or p == 1 or G == 1:
        return 1.0
    return float(p ** G + (1 - p) ** G)


def _passrates_by_id(passrates) -> dict[str, dict]:
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là list các dict.")
    by_id = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng passrate phải là dict.")
        task_id, family, correct = row.get("id"), row.get("family"), row.get("c")
        if not _nonempty_str(task_id) or not _nonempty_str(family):
            raise ValueError(f"id và family phải là str khác rỗng: {task_id!r}")
        if type(correct) is not int or not 0 <= correct <= 8:
            raise ValueError(f"c phải là int từ 0 đến 8: {task_id}")
        if "n" in row and (type(row["n"]) is not int or row["n"] != 8):
            raise ValueError(f"n phải bằng 8: {task_id}")
        if task_id in by_id:
            raise ValueError(f"ID bị trùng: {task_id}")
        by_id[task_id] = row
    return by_id


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    # Pseudo-code
    # 1. Kiểm tra miền tham số và từng dòng -> ValueError.
    # 2. eligible = các dòng có lo <= c <= hi, sắp theo (abs(c - 4), id).
    #    Ít hơn n dòng -> ValueError.
    # 3. Nếu per_family=False: lấy n id đầu của eligible.
    # 4. Ngược lại: gom eligible theo family; mỗi vòng duyệt family theo tên,
    #    lấy id kế tiếp của family đó (bỏ family đã hết), đến khi đủ n.
    if type(n) is not int or n < 0:
        raise ValueError("n phải là int không âm.")
    if type(lo) is not int or type(hi) is not int or not 0 <= lo <= hi <= 8:
        raise ValueError("lo, hi phải là int thỏa 0 <= lo <= hi <= 8.")
    if type(per_family) is not bool:
        raise ValueError("per_family phải là bool.")
    by_id = _passrates_by_id(passrates)
    if n == 0:
        return []
    eligible = sorted((row for row in by_id.values() if lo <= row["c"] <= hi),
                      key=lambda row: (abs(row["c"] - 4), row["id"]))
    if len(eligible) < n:
        raise ValueError(f"Chỉ có {len(eligible)} bài đủ điều kiện, cần {n}.")
    if not per_family:
        return [row["id"] for row in eligible[:n]]
    queues: dict[str, list[str]] = {}
    for row in eligible:
        queues.setdefault(row["family"], []).append(row["id"])
    families = [queues[name] for name in sorted(queues)]
    selected: list[str] = []
    depth = 0
    while True:
        for ids in families:
            if depth < len(ids):
                selected.append(ids[depth])
                if len(selected) == n:
                    return selected
        depth += 1


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    # Pseudo-code
    # 1. Tạo dict id -> c, kiểm id thiếu hoặc lặp -> ValueError.
    # 2. Với mỗi id trong ids: p = c / 8, tính zero_std_prob(p, G).
    # 3. return trung bình (ids rỗng -> 0.0)
    by_id = _passrates_by_id(passrates)
    if type(G) is not int or G < 1:
        raise ValueError("G phải là int ít nhất 1.")
    if not isinstance(ids, list) or not all(isinstance(task_id, str) for task_id in ids):
        raise ValueError("ids phải là list các str.")
    if len(set(ids)) != len(ids):
        raise ValueError("ids có ID lặp.")
    missing = [task_id for task_id in ids if task_id not in by_id]
    if missing:
        raise ValueError(f"Thiếu passrate cho ID: {missing[:3]}")
    if not ids:
        return 0.0
    return sum(zero_std_prob(by_id[task_id]["c"] / 8, G) for task_id in ids) / len(ids)
