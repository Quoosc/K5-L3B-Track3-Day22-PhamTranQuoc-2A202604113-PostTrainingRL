"""Quantify weak-verifier false positives and held-out inflation."""

from collections import defaultdict
from statistics import mean

from .verifiers import verify_final_line, weak_verifier


def _validate_row(row, text_fields, bool_fields):
    if (not isinstance(row, dict)
            or any(not isinstance(row.get(field), str) for field in text_fields)
            or any(type(row.get(field)) is not bool for field in bool_fields)):
        raise ValueError("Invalid verifier evidence row")


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    if not isinstance(rows, list):
        raise ValueError("Expected a case bank list")
    weak = strict = count = 0
    for row in rows:
        _validate_row(row, ("text", "answer"), ("label", "truncated"))
        if not row["label"]:
            count += 1
            weak += weak_verifier(row["text"], row["answer"]) == 1.0
            strict += verify_final_line(row["text"], row["answer"], row["truncated"]) == 1.0
    return {"weak": weak / count if count else 0.0, "strict": strict / count if count else 0.0}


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
    if not isinstance(rows, list):
        raise ValueError("Expected a raw evaluation list")
    scores = defaultdict(dict)
    families = {}
    for row in rows:
        _validate_row(row, ("checkpoint",), ("greedy",))
        if row["checkpoint"] != "dapo" or row["greedy"]:
            continue
        _validate_row(row, ("family", "id", "text", "answer"), ("truncated",))
        task, family, sample = row["id"], row["family"], row.get("sample_idx")
        if (not task or not family or type(sample) is not int or sample < 0
                or families.setdefault(task, family) != family or sample in scores[task]):
            raise ValueError("Ambiguous family or invalid or duplicate sample")
        text, answer = row["text"], row["answer"]
        scores[task][sample] = weak_verifier(text, answer) - verify_final_line(text, answer, row["truncated"])
    by_family = defaultdict(list)
    for task, samples in scores.items():
        by_family[families[task]].append(mean(samples.values()))
    return {family: mean(values) for family, values in sorted(by_family.items())}
