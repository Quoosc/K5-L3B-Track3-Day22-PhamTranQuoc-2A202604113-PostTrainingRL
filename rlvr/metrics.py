"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
from collections.abc import Sequence
from fractions import Fraction
import math
import random
from statistics import mean

def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if any(type(value) is not int for value in (n, c, k)) or not (1 <= k <= n and 0 <= c <= n):
        raise ValueError("Require integers with 1 <= k <= n and 0 <= c <= n")
    if n - c < k:
        return 1.0
    all_draws = math.comb(n, k)
    return (all_draws - math.comb(n - c, k)) / all_draws


def _paired_difference(left: int | float, right: int | float) -> int | float | Fraction:
    try:
        delta = left - right
        if type(delta) is not float or math.isfinite(delta):
            return delta
    except OverflowError:
        # Mixed subtraction can overflow while converting a large integer to float.
        pass
    # Recover from the original operands before averaging the differences.
    return Fraction(left) - Fraction(right)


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
    if (type(iters) is not int or iters < 1 or type(seed) is not int
            or not all(isinstance(values, dict) for values in (a, b, families))
            or not a or a.keys() != b.keys() or a.keys() != families.keys()):
        raise ValueError("Bootstrap requires paired nonempty maps and valid sampling parameters")
    if any(not isinstance(key, str) or not key for key in a):
        raise ValueError("Paired IDs must be nonempty strings")
    grouped = defaultdict(list)
    for key in sorted(a):
        family = families[key]
        if not isinstance(family, str) or not family or not all(
            type(value) is int or (type(value) is float and math.isfinite(value))
            for value in (a[key], b[key])
        ):
            raise ValueError("Invalid family or score in bootstrap input")
        grouped[family].append(_paired_difference(a[key], b[key]))

    strata = [grouped[family] for family in sorted(grouped)]
    rng = random.Random(seed)
    draws = sorted(
        float(mean(deltas[rng.randrange(len(deltas))] for deltas in strata for _ in deltas))
        for _ in range(iters)
    )
    estimate = float(mean(delta for deltas in strata for delta in deltas))
    return estimate, draws[math.ceil(0.025 * iters) - 1], draws[math.ceil(0.975 * iters) - 1]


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
    if not isinstance(rows, list) or not isinstance(k_list, Sequence) or isinstance(k_list, (str, bytes, bytearray)):
        raise ValueError("Expected rows and a sequence of k values")
    if any(type(k) is not int or k < 1 for k in k_list) or len(set(k_list)) != len(k_list):
        raise ValueError("k values must be distinct positive integers")

    checkpoints = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if (not isinstance(row, dict)
                or any(not isinstance(row.get(field), str) or not row[field]
                       for field in ("checkpoint", "family", "id"))
                or any(type(row.get(field)) is not bool for field in ("greedy", "formatted", "truncated"))
                or any(type(row.get(field)) is not int or row[field] < 0
                       for field in ("sample_idx", "correct", "length"))
                or row["correct"] > 1):
            raise ValueError("Invalid scored completion row")
        checkpoints[row["checkpoint"]][row["id"]].append(row)

    summaries = {}
    for checkpoint, by_id in sorted(checkpoints.items()):
        families = defaultdict(list)
        for group in by_id.values():
            n = sum(not row["greedy"] for row in group)
            if (len({row["family"] for row in group}) != 1
                    or len({row["sample_idx"] for row in group}) != len(group)
                    or len(group) - n != 1 or not n or any(k > n for k in k_list)):
                raise ValueError("Invalid sample coverage within a checkpoint and ID")
            families[group[0]["family"]].append(group)
        summaries[checkpoint] = _group_metrics(by_id.values(), k_list)
        summaries[checkpoint]["by_family"] = {
            family: _group_metrics(groups, k_list) for family, groups in sorted(families.items())
        }
    return summaries


def _group_metrics(groups, k_list):
    sampled = [[row["correct"] for row in group if not row["greedy"]] for group in groups]
    rows = [row for group in groups for row in group]
    return {
        **{f"pass_at_{k}": mean(pass_at_k(len(scores), sum(scores), k) for scores in sampled)
           for k in k_list},
        "greedy_accuracy": mean(row["correct"] for row in rows if row["greedy"]),
        "format_rate": mean(int(row["formatted"]) for row in rows),
        "truncation_rate": mean(int(row["truncated"]) for row in rows),
        "mean_length": mean(row["length"] for row in rows),
    }
