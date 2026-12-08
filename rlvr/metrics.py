"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _finite_real(value) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return isinstance(value, int) or math.isfinite(value)


def _nonempty_str(value) -> bool:
    return isinstance(value, str) and value != ""


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    # Pseudo-code
    # 1. Kiểm tra miền -> ValueError.
    # 2. Nếu n - c < k: return 1.0
    # 3. return 1 - C(n - c, k) / C(n, k)      (math.comb)
    if type(n) is not int or type(c) is not int or type(k) is not int:
        raise ValueError("n, c, k phải là int (không nhận bool).")
    if not 1 <= k <= n or not 0 <= c <= n:
        raise ValueError("Cần 1 <= k <= n và 0 <= c <= n.")
    if n - c < k:
        return 1.0
    return 1 - math.comb(n - c, k) / math.comb(n, k)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    # Pseudo-code
    # 1. Kiểm tra ba dict cùng tập id, iters, seed -> ValueError.
    # 2. delta[id] = a[id] - b[id]; gom delta theo family (family và id đều sắp tăng).
    # 3. rng = random.Random(seed)
    # 4. Lặp iters vòng: trong mỗi family có m id, rút m lần rng.randrange(m)
    #    (có hoàn lại); trung bình mọi delta đã rút -> một giá trị của vòng.
    # 5. Sắp các giá trị vòng; lo, hi = phần tử thứ ceil(p * iters) - 1, p = 0.025 và 0.975.
    # 6. return (trung bình delta gốc, lo, hi)
    if not all(isinstance(value, dict) for value in (a, b, families)):
        raise ValueError("a, b, families phải là dict.")
    if not a or a.keys() != b.keys() or a.keys() != families.keys():
        raise ValueError("Ba dict phải có cùng tập ID và ít nhất một ID.")
    if not all(_nonempty_str(task_id) for task_id in a):
        raise ValueError("ID phải là str khác rỗng.")
    if not all(_finite_real(a[task_id]) and _finite_real(b[task_id]) for task_id in a):
        raise ValueError("a và b phải chứa số hữu hạn.")
    if not all(_nonempty_str(family) for family in families.values()):
        raise ValueError("Tên họ phải là str khác rỗng.")
    if type(iters) is not int or iters <= 0:
        raise ValueError("iters phải là int dương.")
    if type(seed) is not int:
        raise ValueError("seed phải là int.")
    # Delta gom theo họ, thứ tự (họ, id) cố định để kết quả không phụ thuộc thứ tự dict đầu vào.
    groups: list[list[float]] = []
    current = None
    for task_id in sorted(a, key=lambda key: (families[key], key)):
        if families[task_id] != current:
            current = families[task_id]
            groups.append([])
        groups[-1].append(a[task_id] - b[task_id])
    total = len(a)
    point = sum(delta for group in groups for delta in group) / total
    randrange = random.Random(seed).randrange
    means = []
    for _ in range(iters):
        drawn = 0.0
        for group in groups:
            size = len(group)
            for _ in range(size):  # gọi randrange(size) đúng size lần, kể cả size = 1 (vẫn tiêu thụ RNG)
                drawn += group[randrange(size)]
        means.append(drawn / total)
    means.sort()
    return point, means[math.ceil(0.025 * iters) - 1], means[math.ceil(0.975 * iters) - 1]


def _summary(pairs: list[dict], stats: dict, k_list) -> dict:
    """Các khóa số cho một nhóm cặp (checkpoint, id) đã sắp theo id và thống kê theo dòng."""
    summary = {f"pass_at_{k}": sum(pass_at_k(pair["n"], pair["c"], k) for pair in pairs) / len(pairs)
               for k in k_list}
    summary["greedy_accuracy"] = sum(pair["greedy_correct"] for pair in pairs) / len(pairs)
    summary["format_rate"] = stats["formatted"] / stats["rows"]
    summary["truncation_rate"] = stats["truncated"] / stats["rows"]
    summary["mean_length"] = stats["length"] / stats["rows"]
    return summary


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    # Pseudo-code
    # 1. Kiểm tra schema và miền -> ValueError. rows rỗng -> {}.
    # 2. Gom rows theo checkpoint. Với mỗi checkpoint (và với mỗi family trong by_family):
    #        pass_at_k: với mỗi id, n = số mẫu thường (greedy=False), c = số đúng;
    #                   trung bình pass_at_k(n, c, k) trên các id
    #        greedy_accuracy: trung bình correct trên các dòng greedy
    #        format_rate, truncation_rate, mean_length: trung bình trên mọi dòng
    if (not isinstance(k_list, (list, tuple)) or not all(type(k) is int and k > 0 for k in k_list)
            or len(set(k_list)) != len(k_list)):
        raise ValueError("k_list phải là dãy int dương không trùng.")
    if not isinstance(rows, list):
        raise ValueError("rows phải là list các dict.")
    pairs: dict[tuple[str, str], dict] = {}
    stats: dict[tuple[str, str | None], dict] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        checkpoint, family, task_id = row.get("checkpoint"), row.get("family"), row.get("id")
        if not _nonempty_str(checkpoint) or not _nonempty_str(family) or not _nonempty_str(task_id):
            raise ValueError("checkpoint, family, id phải là str khác rỗng.")
        sample_idx, correct, length = row.get("sample_idx"), row.get("correct"), row.get("length")
        if type(sample_idx) is not int or sample_idx < 0:
            raise ValueError(f"sample_idx phải là int không âm: {task_id}")
        if any(type(row.get(key)) is not bool for key in ("greedy", "formatted", "truncated")):
            raise ValueError(f"greedy, formatted, truncated phải là bool: {task_id}")
        if type(correct) is not int or correct not in (0, 1):
            raise ValueError(f"correct phải là int 0 hoặc 1: {task_id}")
        if type(length) is not int or length < 0:
            raise ValueError(f"length phải là int không âm: {task_id}")
        pair = pairs.setdefault((checkpoint, task_id), {"family": family, "samples": set(), "n": 0, "c": 0,
                                                       "greedy": 0, "greedy_correct": 0})
        if pair["family"] != family:
            raise ValueError(f"ID thuộc nhiều họ: {checkpoint} {task_id}")
        if sample_idx in pair["samples"]:
            raise ValueError(f"Trùng sample_idx: {checkpoint} {task_id} {sample_idx}")
        pair["samples"].add(sample_idx)
        if row["greedy"]:
            pair["greedy"] += 1
            pair["greedy_correct"] += correct
        else:
            pair["n"] += 1
            pair["c"] += correct
        # Tổng theo dòng là số nguyên nên chính xác, không phụ thuộc thứ tự cộng.
        for key in ((checkpoint, None), (checkpoint, family)):
            bucket = stats.setdefault(key, {"rows": 0, "formatted": 0, "truncated": 0, "length": 0})
            bucket["rows"] += 1
            bucket["formatted"] += row["formatted"]
            bucket["truncated"] += row["truncated"]
            bucket["length"] += length
    for (checkpoint, task_id), pair in pairs.items():
        if pair["n"] < 1 or pair["greedy"] != 1:
            raise ValueError(f"Cần ít nhất một mẫu thường và đúng một greedy: {checkpoint} {task_id}")
        if any(k > pair["n"] for k in k_list):
            raise ValueError(f"k vượt số mẫu thường: {checkpoint} {task_id}")
    if not pairs:
        return {}
    # Cộng pass@k theo id đã sắp để kết quả không phụ thuộc thứ tự dòng.
    by_checkpoint: dict[str, list[dict]] = {}
    for checkpoint, task_id in sorted(pairs, key=lambda key: (key[0], key[1])):
        by_checkpoint.setdefault(checkpoint, []).append(pairs[checkpoint, task_id])
    result = {}
    for checkpoint, checkpoint_pairs in by_checkpoint.items():
        summary = _summary(checkpoint_pairs, stats[checkpoint, None], k_list)
        by_family: dict[str, list[dict]] = {}
        for pair in checkpoint_pairs:
            by_family.setdefault(pair["family"], []).append(pair)
        summary["by_family"] = {family: _summary(by_family[family], stats[checkpoint, family], k_list)
                                for family in sorted(by_family)}
        result[checkpoint] = summary
    return result
