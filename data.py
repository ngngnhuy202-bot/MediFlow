"""Người 1 - Dữ liệu và thuật toán nền.

Quy ước chung (mục 3 PDF):
- Mã khoa: CC, NOI, TM, HH, TK, CTCH, TH
- Mức ưu tiên: số nguyên 1 (khẩn nhất) -> 5
- Thời gian: số phút tính từ đầu ca (float), ca 8 giờ = 480 phút
- Mã bệnh nhân: chuỗi dạng BN00001
- Tiền: VND, số nguyên khi chia hóa đơn
- Trạng thái đăng ký: OK, DUPLICATE, INVALID
"""

from __future__ import annotations

import math
import random
import re
from bisect import bisect_left

# ---------------------------------------------------------------------------
# 1. Bảng tham số: 7 khoa
# ---------------------------------------------------------------------------

# SLA (phút chờ tối đa cho phép theo mức) - dùng cho hạn chót EDF
SLA_MINUTES = {1: 10, 2: 20, 3: 40, 4: 60, 5: 90}

DEPARTMENTS = {
    "CC":   {"name": "Cấp cứu",              "doctors": 3, "avg_visit": 18.0, "base_fee": 350_000},
    "NOI":  {"name": "Nội tổng hợp",         "doctors": 4, "avg_visit": 15.0, "base_fee": 250_000},
    "TM":   {"name": "Tim mạch",             "doctors": 2, "avg_visit": 22.0, "base_fee": 320_000},
    "HH":   {"name": "Hô hấp",               "doctors": 2, "avg_visit": 20.0, "base_fee": 300_000},
    "TK":   {"name": "Thần kinh",            "doctors": 2, "avg_visit": 24.0, "base_fee": 340_000},
    "CTCH": {"name": "Chấn thương - Chỉnh hình", "doctors": 3, "avg_visit": 16.0, "base_fee": 280_000},
    "TH":   {"name": "Tai Mũi Họng",         "doctors": 2, "avg_visit": 14.0, "base_fee": 220_000},
}

DEPT_NAMES = {code: info["name"] for code, info in DEPARTMENTS.items()}

LEVEL_LABELS = {
    1: "M1 - Khẩn cấp",
    2: "M2 - Rất ưu tiên",
    3: "M3 - Ưu tiên",
    4: "M4 - Thường",
    5: "M5 - Không ưu tiên",
}

ID_PATTERN = re.compile(r"^BN\d{5}$")


# ---------------------------------------------------------------------------
# 2. Hồ sơ bệnh nhân (dict) và hai tập chống trùng
# ---------------------------------------------------------------------------

def new_patient(pid: str, age: int, symptoms: list[str] | None = None,
                vitals: dict | None = None, pain: int = 0, bhyt: float = 0.8,
                arrival: float = 0.0, level: int = 5, dept: str | None = None) -> dict:
    """Tạo hồ sơ bệnh nhân theo hợp đồng:
    mã định danh, tuổi, triệu chứng, sinh hiệu, mức đau, tỷ lệ BHYT,
    giờ đến, mức ưu tiên, khoa.
    """
    return {
        "id": pid,
        "age": age,
        "symptoms": symptoms or [],
        "vitals": vitals or {"rr": 16, "spo2": 98, "sbp": 120,
                             "pulse": 76, "consciousness": "alert", "temp": 36.6},
        "pain": pain,            # 0..10
        "bhyt": bhyt,            # 0.0, 0.8, 1.0
        "arrival": float(arrival),
        "level": level,
        "dept": dept,
        "status": "REGISTERED",  # REGISTERED / TRIAGED / WAITING / CALLED / SERVED / LWBS
    }


class DuplicateSets:
    """Hai tập chống trùng: tập mã định danh BN và tập mã giao dịch."""

    def __init__(self):
        self.patient_ids: set[str] = set()
        self.txn_ids: set[str] = set()

    def add_patient(self, pid: str) -> bool:
        if pid in self.patient_ids:
            return False
        self.patient_ids.add(pid)
        return True

    def has_patient(self, pid: str) -> bool:
        return pid in self.patient_ids

    def add_txn(self, txn: str) -> bool:
        if txn in self.txn_ids:
            return False
        self.txn_ids.add(txn)
        return True

    def has_txn(self, txn: str) -> bool:
        return txn in self.txn_ids


# ---------------------------------------------------------------------------
# 3. Dữ liệu mẫu: 15 bệnh nhân viết tay, phủ đủ mức 1..5, có 1 cặp trùng mã
# ---------------------------------------------------------------------------

def sample_patients() -> list[dict]:
    """15 bệnh nhân mẫu cho demo/kiểm thử.

    Phủ đủ mức 1->5; BN00002 xuất hiện hai lần (cặp trùng mã) để test DUPLICATE.
    """
    rows = [
        # id, age, symptoms, vitals, pain, bhyt, arrival, level, dept
        ("BN00001", 68, ["đau ngực", "khó thở"],
         {"rr": 28, "spo2": 88, "sbp": 86, "pulse": 118, "consciousness": "alert", "temp": 37.2},
         8, 0.8, 2.0, 1, "CC"),
        ("BN00002", 45, ["đau đầu"],
         {"rr": 16, "spo2": 97, "sbp": 148, "pulse": 88, "consciousness": "alert", "temp": 36.8},
         5, 1.0, 6.0, 3, "TK"),
        ("BN00002", 45, ["đau đầu"],  # trùng mã với BN00002 ở trên
         {"rr": 16, "spo2": 97, "sbp": 148, "pulse": 88, "consciousness": "alert", "temp": 36.8},
         5, 1.0, 6.5, 3, "TK"),
        ("BN00003", 7, ["ho", "sốt"],
         {"rr": 24, "spo2": 95, "sbp": 100, "pulse": 110, "consciousness": "alert", "temp": 38.6},
         3, 0.8, 10.0, 2, "HH"),
        ("BN00004", 52, ["đau bụng"],
         {"rr": 18, "spo2": 98, "sbp": 124, "pulse": 80, "consciousness": "alert", "temp": 37.0},
         6, 0.8, 15.0, 3, "NOI"),
        ("BN00005", 81, ["lơ mơ", "chóng mặt"],
         {"rr": 12, "spo2": 90, "sbp": 158, "pulse": 62, "consciousness": "voice", "temp": 36.4},
         2, 1.0, 18.0, 1, "TK"),
        ("BN00006", 29, ["sổ mũi", "hắt hơi"],
         {"rr": 16, "spo2": 98, "sbp": 118, "pulse": 72, "consciousness": "alert", "temp": 36.7},
         1, 0.0, 22.0, 5, "TH"),
        ("BN00007", 60, ["tức ngực", "huyết áp cao"],
         {"rr": 20, "spo2": 94, "sbp": 178, "pulse": 96, "consciousness": "alert", "temp": 36.9},
         4, 0.8, 25.0, 2, "TM"),
        ("BN00008", 33, ["đau khớp gối"],
         {"rr": 15, "spo2": 99, "sbp": 122, "pulse": 74, "consciousness": "alert", "temp": 36.6},
         5, 0.8, 30.0, 4, "CTCH"),
        ("BN00009", 5, ["ho", "khó thở nhẹ"],
         {"rr": 30, "spo2": 92, "sbp": 95, "pulse": 125, "consciousness": "alert", "temp": 38.9},
         4, 1.0, 33.0, 2, "HH"),
        ("BN00010", 47, ["đau răng"],
         {"rr": 16, "spo2": 98, "sbp": 120, "pulse": 76, "consciousness": "alert", "temp": 36.5},
         7, 0.0, 38.0, 4, "TH"),
        ("BN00011", 74, ["tiêu chảy", "mệt mỏi"],
         {"rr": 18, "spo2": 95, "sbp": 98, "pulse": 92, "consciousness": "alert", "temp": 37.8},
         3, 0.8, 42.0, 3, "NOI"),
        ("BN00012", 19, ["trầy xước tay"],
         {"rr": 14, "spo2": 99, "sbp": 116, "pulse": 70, "consciousness": "alert", "temp": 36.6},
         2, 0.0, 46.0, 5, "CTCH"),
        ("BN00013", 58, ["khó thở", "thở nhanh"],
         {"rr": 34, "spo2": 85, "sbp": 92, "pulse": 128, "consciousness": "pain", "temp": 37.5},
         6, 0.8, 50.0, 1, "CC"),
        ("BN00014", 36, ["đau họng", "sốt nhẹ"],
         {"rr": 17, "spo2": 97, "sbp": 121, "pulse": 78, "consciousness": "alert", "temp": 37.9},
         3, 0.8, 55.0, 4, "TH"),
    ]
    patients = []
    for pid, age, sym, vit, pain, bhyt, arr, level, dept in rows:
        patients.append(new_patient(pid, age, sym, vit, pain, bhyt, arr, level, dept))
    return patients


# ---------------------------------------------------------------------------
# 4. Sinh dữ liệu mô phỏng: gen_patients(seed, rate_scale)
#    Quá trình Poisson theo giờ, có giờ cao điểm, ~480 BN cho ca 480 phút.
# ---------------------------------------------------------------------------

# Cường độ đến (bệnh nhân / giờ) theo 8 giờ đầu ca; giờ cao điểm 9h-11h, 14h-16h
# Tổng kỳ vọng ~464 BN/ca (rate 1.0), dao động Poisson quanh ~480.
_HOURLY_RATE = [36, 48, 78, 88, 66, 56, 50, 42]

_SYMPTOM_POOL = [
    (["ho"], "HH", 1), (["sốt"], "CC", 1), (["đau đầu"], "TK", 2),
    (["đau ngực"], "TM", 3), (["khó thở"], "HH", 3), (["huyết áp cao"], "TM", 2),
    (["đau bụng"], "NOI", 2), (["tiêu chảy"], "NOI", 1), (["đau khớp"], "CTCH", 2),
    (["chảy máu mũi"], "TH", 1), (["đau họng"], "TH", 1), (["sổ mũi"], "TH", 1),
    (["lơ mơ"], "TK", 3), (["chóng mặt"], "CC", 2), (["đau lưng"], "CTCH", 1),
]

_VITALS_NORMAL = dict(rr=16, spo2=98, sbp=120, pulse=76, consciousness="alert", temp=36.6)


def gen_patients(seed: int = 42, rate_scale: float = 1.0) -> list[dict]:
    """Sinh khoảng 480 bệnh nhân cho ca 8 giờ (480 phút).

    - Giờ đến: quá trình Poisson không thuần nhất (mũ giữa các lần đến),
      cường độ đổi theo giờ và nhân với ``rate_scale`` (0.8 / 1.0 / 1.2).
    - seed cố định để ai chạy cũng ra cùng dữ liệu.
    """
    rng = random.Random(seed)
    patients: list[dict] = []
    t = 0.0
    seq = 1
    while t < 480.0:
        hour = min(int(t // 60), 7)
        rate_per_minute = (_HOURLY_RATE[hour] * rate_scale) / 60.0
        gap = rng.expovariate(rate_per_minute)
        t += gap
        if t >= 480.0:
            break
        age = max(1, min(98, int(rng.gauss(46, 20))))
        sym, dept_hint, _risk = rng.choice(_SYMPTOM_POOL)
        vitals = dict(_VITALS_NORMAL)
        # ~25% trường hợp có sinh hiệu bất nhẹ
        if rng.random() < 0.25:
            vitals["rr"] = rng.choice([10, 12, 22, 26])
            vitals["spo2"] = rng.choice([93, 94, 95, 90])
            vitals["sbp"] = rng.choice([96, 102, 150, 168])
            vitals["pulse"] = rng.choice([55, 95, 105])
        pain = rng.randint(0, 8)
        bhyt = rng.choices([0.0, 0.8, 1.0], weights=[3, 5, 2])[0]
        level = rng.choices([1, 2, 3, 4, 5], weights=[8, 18, 30, 26, 18])[0]
        pid = f"BN{seq:05d}"
        patients.append(new_patient(pid, age, list(sym), vitals, pain, bhyt,
                                    arrival=t, level=level, dept=dept_hint))
        seq += 1
    return patients


# ---------------------------------------------------------------------------
# 5. Tìm kiếm: tuần tự, nhị phân, dict
# ---------------------------------------------------------------------------

def linear_search(records: list[dict], key: str, value) -> int:
    """Tìm tuần tự: trả về chỉ số đầu tiên khớp, -1 nếu không có."""
    for i, rec in enumerate(records):
        if rec.get(key) == value:
            return i
    return -1


def binary_search(sorted_records: list[dict], key: str, value) -> int:
    """Tìm nhị phân trên danh sách ĐÃ SẮP XẾP theo ``key``; trả về chỉ số hoặc -1."""
    lo, hi = 0, len(sorted_records) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if sorted_records[mid][key] == value:
            return mid
        if sorted_records[mid][key] < value:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1


def index_by_key(records: list[dict], key: str = "id") -> dict:
    """Tập/ từ điển tra cứu: dict cho mã định danh (O(1) trung bình)."""
    return {rec[key]: rec for rec in records}


# ---------------------------------------------------------------------------
# 6. Sắp xếp: insertion sort và merge sort tự cài (merge ổn định)
# ---------------------------------------------------------------------------

def insertion_sort(records: list[dict], key: str) -> list[dict]:
    """Insertion sort: tốt nhất O(n), trung bình/xấu O(n^2). Không sửa đầu vào."""
    arr = list(records)
    for i in range(1, len(arr)):
        cur = arr[i]
        j = i - 1
        while j >= 0 and arr[j][key] > cur[key]:
            arr[j + 1] = arr[j]
            j -= 1
        arr[j + 1] = cur
    return arr


def merge_sort(records: list[dict], key: str) -> list[dict]:
    """Merge sort ổn định: khi khóa bằng nhau giữ nguyên thứ tự đến. O(n log n)."""
    arr = list(records)

    def _sort(a):
        if len(a) <= 1:
            return a
        mid = len(a) // 2
        left = _sort(a[:mid])
        right = _sort(a[mid:])
        out = []
        i = j = 0
        while i < len(left) and j < len(right):
            # <= để giữ ổn định: phần tử trái (đến trước) đứng trước khi bằng khóa
            if left[i][key] <= right[j][key]:
                out.append(left[i])
                i += 1
            else:
                out.append(right[j])
                j += 1
        out.extend(left[i:])
        out.extend(right[j:])
        return out

    return _sort(arr)


def sort_builtin(records: list[dict], key: str) -> list[dict]:
    """Đối chiếu với sorted() của Python (Timsort, ổn định)."""
    return sorted(records, key=lambda r: r[key])


def arrivals_between(records: list[dict], t1: float, t2: float,
                      time_key: str = "arrival") -> list[dict]:
    """Lọc bệnh nhân đến trong [t1, t2] bằng bisect trên mảng thời gian đã sắp."""
    indexed = sorted((r[time_key], r["id"]) for r in records)
    times = [t for t, _ in indexed]
    lo = bisect_left(times, t1)
    hi = bisect_left(times, t2)
    ids = {pid for _, pid in indexed[lo:hi]}
    return [r for r in records if r["id"] in ids]
