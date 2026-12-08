"""Split tasks and calibrate offline group sampling."""

from collections import defaultdict, deque
import json
import re
from statistics import mean

from .prompting import prompt_hash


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
    if not isinstance(expr, str):
        raise TypeError("expr must be a string")
    tokens = iter(re.finditer(r"[0-9]+|[^\s]", expr))
    token = next(tokens, None)
    precedence = {"+": 1, "-": 1, "*": 2}

    def advance():
        nonlocal token
        previous = token
        token = next(tokens, None)
        return previous

    def primary():
        first = advance()
        if first is None:
            raise ValueError("Missing operand")
        value = first[0]
        if value == "(":
            inner = parse(1)
            if token is None or advance()[0] != ")":
                raise ValueError("Missing closing parenthesis")
            return inner
        sign = ""
        if value == "-" and token is not None and token.start() == first.end():
            sign = "-"
            value = advance()[0]
        if not re.fullmatch(r"[0-9]+", value):
            raise ValueError("Expected an integer literal")
        digits = value.lstrip("0")
        return sign + digits if digits else "0"

    def parse(minimum):
        left = primary()
        while token is not None and precedence.get(token[0], 0) >= minimum:
            op = advance()[0]
            right = parse(precedence[op] + 1)
            if op != "-" and right < left:
                left, right = right, left
            left = f"({left}{op}{right})"
        return left

    try:
        fingerprint = parse(1)
    except RecursionError as error:
        raise ValueError("Expression nesting is too deep") from error
    if token is not None:
        raise ValueError("Unexpected expression token")
    return fingerprint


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
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    result = {"train_pool": [], "dev": [], "heldout": []}
    priority = {"heldout": 0, "dev": 1, "train_pool": 2}
    prepared = []
    for row in rows:
        _validate_identity(row)
        split = row.get("split")
        if not isinstance(split, str) or split not in result:
            raise ValueError("Invalid input split")
        if row["family"] in heldout_families:
            split = "heldout"
        elif split == "heldout":
            raise ValueError("Held-out split contains a training family")

        prompt = row.get("prompt")
        if not isinstance(prompt, list) or any(
            not isinstance(msg, dict)
            or not isinstance(msg.get("role"), str)
            or not isinstance(msg.get("content"), str)
            for msg in prompt
        ):
            raise ValueError("Invalid chat prompt")
        try:
            keys = (row["id"], prompt_hash(prompt), expr_fingerprint(row.get("expr")))
            canonical = json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid data for {row['id']}") from error
        prepared.append(((row["id"], priority[split], canonical), split, keys, row))

    seen = (set(), set(), set())
    for _, split, keys, row in sorted(prepared, key=lambda item: item[0]):
        if not any(key in visited for key, visited in zip(keys, seen)):
            result[split].append(row)
            for key, visited in zip(keys, seen):
                visited.add(key)
    return result


def _validate_identity(row):
    if not isinstance(row, dict) or any(
        not isinstance(row.get(key), str) or not row[key] for key in ("id", "family")
    ):
        raise ValueError("Each row needs a nonempty id and family")


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if type(p) not in (int, float) or not 0 <= p <= 1 or type(G) is not int or G < 1:
        raise ValueError("Require a probability p and a positive integer G")
    return float(p ** G + (1 - p) ** G)


def _validated_passrates(passrates):
    if not isinstance(passrates, list):
        raise ValueError("passrates must be a list")
    by_id = {}
    for row in passrates:
        _validate_identity(row)
        c, samples = row.get("c"), row.get("n", 8)
        if type(c) is not int or not 0 <= c <= 8 or type(samples) is not int or samples != 8:
            raise ValueError("Calibration requires an integer count from eight samples")
        if row["id"] in by_id:
            raise ValueError(f"Duplicate calibration id: {row['id']}")
        by_id[row["id"]] = row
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
    if (any(type(value) is not int for value in (n, lo, hi)) or n < 0
            or not 0 <= lo <= hi <= 8 or type(per_family) is not bool):
        raise ValueError("Invalid calibration selection parameters")
    by_id = _validated_passrates(passrates)
    eligible = sorted(
        (row for row in by_id.values() if lo <= row["c"] <= hi),
        key=lambda row: (abs(row["c"] - 4), row["id"]),
    )
    if len(eligible) < n:
        raise ValueError("Too few eligible calibration rows")
    if not per_family:
        return [row["id"] for row in eligible[:n]]
    families = defaultdict(deque)
    for row in eligible:
        families[row["family"]].append(row["id"])
    queue = deque(families[family] for family in sorted(families))
    selected = []
    for _ in range(n):
        family = queue.popleft()
        selected.append(family.popleft())
        if family:
            queue.append(family)
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    by_id = _validated_passrates(passrates)
    if type(G) is not int or G < 1:
        raise ValueError("G must be a positive integer")
    if not isinstance(ids, list) or any(
        not isinstance(item, str) or item not in by_id for item in ids
    ) or len(set(ids)) != len(ids):
        raise ValueError("IDs must be distinct and present in the calibration data")
    return mean(zero_std_prob(by_id[item]["c"] / 8, G) for item in ids) if ids else 0.0
