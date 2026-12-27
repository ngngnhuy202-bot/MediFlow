"""Người 4 - Tích hợp, tài chính, demo (phần lõi không phụ thuộc Streamlit).

- make_invoice: tổng chi phí, phần BHYT chi trả, phần bệnh nhân trả.
- pay(): NOT_FOUND / ALREADY_PAID / DUPLICATE_TXN / AMOUNT_MISMATCH / ALERT_LARGE / OK.
- Top-k hóa đơn lớn nhất bằng min-heap kích thước k.
- Giám sát thời gian thực: deque đơn điệu cho thời gian chờ lớn nhất 15 phút gần nhất.
- Import / Export CSV cho danh sách bệnh nhân và hóa đơn.
"""

from __future__ import annotations

import csv
import heapq
import os
import tempfile
from collections import deque

from .data import DEPARTMENTS

LARGE_BILL_THRESHOLD = 20_000_000  # 20 triệu VND -> cảnh báo ALERT_LARGE


# ---------------------------------------------------------------------------
# 1. Hóa đơn
# ---------------------------------------------------------------------------

class Finance:
    def __init__(self):
        self.invoices: dict[str, dict] = {}
        self.txn_seen: set[str] = set()
        self._seq = 0

    def make_invoice(self, patient: dict, items: list[dict] | None = None) -> dict:
        """items: [{"name": ..., "qty": int, "price": int}]. Không có thì lấy phí cơ bản khoa."""
        self._seq += 1
        invoice_id = f"HD{self._seq:05d}"
        items = items or []
        if not items:
            base = DEPARTMENTS.get(patient.get("dept") or "NOI",
                                   DEPARTMENTS["NOI"])["base_fee"]
            items = [{"name": f"Phí khám {base.get('name', '')}",
                      "qty": 1, "price": base}]
        total = sum(it["qty"] * it["price"] for it in items)
        ratio = patient.get("bhyt", 0.8)
        bhyt_pay = int(round(total * ratio))
        patient_pay = total - bhyt_pay
        invoice = {
            "invoice_id": invoice_id,
            "patient_id": patient["id"],
            "items": items,
            "total": total,
            "bhyt_pay": bhyt_pay,
            "patient_pay": patient_pay,
            "bhyt_ratio": ratio,
            "status": "UNPAID",
            "txn_id": None,
        }
        self.invoices[invoice_id] = invoice
        return invoice

    def pay(self, invoice_id: str, txn_id: str, amount: int) -> str:
        """Trả về một trong:
        OK, ALERT_LARGE, NOT_FOUND, ALREADY_PAID, DUPLICATE_TXN, AMOUNT_MISMATCH.
        """
        invoice = self.invoices.get(invoice_id)
        if invoice is None:
            return "NOT_FOUND"
        if invoice["status"] in ("PAID", "ALERT_LARGE"):
            return "ALREADY_PAID"
        if txn_id in self.txn_seen:
            return "DUPLICATE_TXN"
        if amount != invoice["patient_pay"]:
            return "AMOUNT_MISMATCH"
        self.txn_seen.add(txn_id)
        invoice["txn_id"] = txn_id
        if invoice["patient_pay"] >= LARGE_BILL_THRESHOLD:
            invoice["status"] = "ALERT_LARGE"
            return "ALERT_LARGE"
        invoice["status"] = "PAID"
        return "OK"


# ---------------------------------------------------------------------------
# 2. Top-k bằng min-heap kích thước k
# ---------------------------------------------------------------------------

def top_k(invoices: list[dict], k: int, key: str = "patient_pay") -> list[dict]:
    """k hóa đơn lớn nhất; min-heap size k -> O(n log k). Trả về giảm dần."""
    heap: list[tuple] = []
    for inv in invoices:
        item = (inv[key], inv["invoice_id"], inv)
        if len(heap) < k:
            heapq.heappush(heap, item)
        elif inv[key] > heap[0][0]:
            heapq.heapreplace(heap, item)
    result = [item[2] for item in heap]
    result.sort(key=lambda r: r[key], reverse=True)
    return result


def top_k_builtin(invoices: list[dict], k: int, key: str = "patient_pay") -> list[dict]:
    """Đối chiếu với sorted() (O(n log n))."""
    return sorted(invoices, key=lambda r: r[key], reverse=True)[:k]


# ---------------------------------------------------------------------------
# 3. Giám sát thời gian thực: deque đơn điệu, cửa sổ trượt 15 phút
# ---------------------------------------------------------------------------

class WaitMonitor:
    """Deque đơn điệu giảm dần về thời gian chờ; cửa sổ 15 phút gần nhất.

    Thời gian chỉ được tiến tới (không lùi). Mỗi add: O(1) khấu hao do
    mỗi bản ghi bị đẩy vào/r-ra đúng một lần.
    """

    WINDOW_MINUTES = 15.0

    def __init__(self):
        self._dq: deque[tuple[float, float]] = deque()
        self._last_t = -1.0

    def add(self, t: float, wait: float) -> None:
        if t < self._last_t:
            raise ValueError("Thời gian cửa sổ trượt chỉ được tiến, không lùi")
        self._last_t = t
        while self._dq and self._dq[-1][1] <= wait:
            self._dq.pop()
        self._dq.append((t, wait))
        while self._dq and t - self._dq[0][0] > self.WINDOW_MINUTES:
            self._dq.popleft()

    def max_wait(self) -> float:
        return self._dq[0][1] if self._dq else 0.0

    def snapshot(self) -> list[tuple[float, float]]:
        return list(self._dq)


# ---------------------------------------------------------------------------
# 4. Import / Export CSV (an toàn: validate trước khi ghi, không phá dữ liệu gốc)
# ---------------------------------------------------------------------------

PATIENT_FIELDS = ["id", "age", "arrival", "level", "dept", "bhyt", "pain",
                  "status", "symptoms"]
INVOICE_FIELDS = ["invoice_id", "patient_id", "total", "bhyt_pay",
                  "patient_pay", "bhyt_ratio", "status", "txn_id"]


def export_csv(path: str, rows: list[dict], fields: list[str]) -> str:
    """Ghi qua file tạm rồi thay thế nguyên tử; chỉ ghi khi mọi dòng hợp lệ."""
    valid, errors = validate_rows(rows, fields)
    if errors:
        raise ValueError(f"Có dòng không hợp lệ, không ghi đè: {errors[:3]}")
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(path)),
                               suffix=".tmp", text=True)
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            for row in valid:
                writer.writerow(row)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    return path


def validate_rows(rows: list[dict], fields: list[str]) -> tuple[list[dict], list[str]]:
    valid, errors = [], []
    seen_ids: set[str] = set()
    for i, row in enumerate(rows, start=2):  # dòng 1 là header
        for col in fields:
            if col not in row or row[col] in (None, ""):
                errors.append(f"Dòng {i}: thiếu cột {col}")
                break
        else:
            # kiểm tra số tiền / số không âm
            for num_col in ("total", "bhyt_pay", "patient_pay", "age",
                            "arrival", "level", "pain", "bhyt"):
                if num_col in fields and row.get(num_col) not in (None, ""):
                    try:
                        val = float(row[num_col])
                    except (TypeError, ValueError):
                        errors.append(f"Dòng {i}: cột {num_col} không phải số")
                        break
                    if val < 0:
                        errors.append(f"Dòng {i}: cột {num_col} âm")
                        break
            else:
                pid = str(row.get("id") or row.get("invoice_id") or "")
                if pid in seen_ids:
                    errors.append(f"Dòng {i}: trùng mã {pid}")
                else:
                    seen_ids.add(pid)
                    valid.append(row)
    return valid, errors


def import_csv(path: str, fields: list[str]) -> tuple[list[dict], list[str]]:
    """Đọc CSV; trả (hợp lệ, lỗi). Bỏ dòng thiếu cột, số âm/không phải số, mã trùng."""
    valid, errors = [], []
    if not os.path.exists(path):
        return [], [f"Không tìm thấy file: {path}"]
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        raw = list(reader)
    if not raw:
        errors.append("CSV rỗng (chỉ có header hoặc không có dữ liệu)")
    rows, row_errors = validate_rows(raw, fields)
    valid.extend(rows)
    errors.extend(row_errors)
    return valid, errors
