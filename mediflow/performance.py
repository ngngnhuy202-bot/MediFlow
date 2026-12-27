"""Đo hiệu năng (tổng hợp đo đạc của Người 1, 2, 4).

- Tìm kiếm: tuần tự O(n) / nhị phân O(log n, cần sắp xếp) / dict O(1) trung bình.
- Sắp xếp: insertion O(n^2) tốt nhất O(n) / merge ổn định O(n log n) / sorted().
- Cấu trúc: deque so với list.pop(0); heap so với sắp xếp lại mỗi lần;
  Trie so với quét toàn bộ từ điển.
"""

from __future__ import annotations

import random
import time

from .data import (gen_patients, linear_search, binary_search, index_by_key,
                   insertion_sort, merge_sort, sort_builtin)
from .structures import (RegistrationQueue, ListQueue, PriorityQueue,
                         build_symptom_trie, make_edf_key)


def _time_ms(fn, repeats: int = 3) -> float:
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        best = min(best, (time.perf_counter() - t0) * 1000)
    return round(best, 3)


# ---------------------------------------------------------------------------
# 1. Tìm kiếm tại 100 / 1.000 / 10.000 bản ghi
# ---------------------------------------------------------------------------

def bench_search(n_values=(100, 1_000, 10_000)) -> list[dict]:
    base = gen_patients(seed=7, rate_scale=1.0)
    rows = []
    for n in n_values:
        records = (base * ((n // len(base)) + 1))[:n]
        target = records[-1]["id"]
        by_id = index_by_key(records, "id")
        sorted_records = sorted(records, key=lambda r: r["id"])
        t_linear = _time_ms(lambda: linear_search(records, "id", target))
        t_binary = _time_ms(lambda: binary_search(sorted_records, "id", target))
        t_dict = _time_ms(lambda: by_id.get(target))
        rows.append({"n": n, "linear_ms": t_linear,
                     "binary_ms": t_binary, "dict_ms": t_dict})
    return rows


# ---------------------------------------------------------------------------
# 2. Sắp xếp: insertion / merge / sorted()
# ---------------------------------------------------------------------------

def bench_sort(n: int = 2_000, seed: int = 3) -> list[dict]:
    rng = random.Random(seed)
    records = []
    for i in range(n):
        records.append({"id": f"BN{i:05d}", "level": rng.randint(1, 5),
                        "arrival": rng.random() * 480, "fee": rng.randint(0, 5_000_000)})
    rows = []
    for key in ("level", "arrival", "fee"):
        rows.append({
            "key": key,
            "insertion_ms": _time_ms(lambda: insertion_sort(records, key), repeats=1),
            "merge_ms": _time_ms(lambda: merge_sort(records, key)),
            "sorted_ms": _time_ms(lambda: sort_builtin(records, key)),
        })
    return rows


# ---------------------------------------------------------------------------
# 3. Cấu trúc: deque vs list.pop(0); heap vs resort; Trie vs quét từ điển
# ---------------------------------------------------------------------------

def bench_structures(n: int = 5_000) -> list[dict]:
    rows = []

    # deque vs list.pop(0)
    qd, ql = RegistrationQueue(), ListQueue()
    for i in range(n):
        qd.enqueue({"id": str(i)})
        ql.enqueue({"id": str(i)})
    rows.append({"structure": "deque.popleft vs list.pop(0)",
                 "deque_ms": _time_ms(lambda: [qd.dequeue() for _ in range(n)]),
                 "alt_ms": _time_ms(lambda: [ql.dequeue() for _ in range(n)]),
                 "note": "list.pop(0) dịch chuyển O(n) mỗi lần"})

    # heap push/pop vs sắp xếp lại mỗi lần pop
    items = [{"id": str(i), "arrival": i * 0.1, "level": i % 5 + 1} for i in range(n)]

    def heap_run():
        heap = PriorityQueue(make_edf_key())
        for p in items:
            heap.push(p)
        out = []
        while len(heap):
            out.append(heap.pop())
        return out

    def resort_each():
        out = []
        tmp = [dict(p) for p in items]
        while tmp:
            tmp.sort(key=lambda p: (p["arrival"] + 20 * p["level"], p["level"],
                                     p["arrival"], p["id"]))
            out.append(tmp.pop(0))
        return out

    t_heap = _time_ms(heap_run)
    t_resort = _time_ms(resort_each, repeats=1)
    rows.append({"structure": "heap (push+pop) vs sắp xếp lại mỗi lần pop",
                 "deque_ms": t_heap, "alt_ms": t_resort,
                 "note": "heap O(log n)/thao tác; resort O(n log n) mỗi lần"})

    # Trie extract vs quét toàn bộ từ điển
    trie = build_symptom_trie()
    rng = random.Random(11)
    sentences = [" ".join(rng.choice(trie.clusters).split()) for _ in range(300)]
    dict_clusters = trie.clusters
    t_trie = _time_ms(lambda: [trie.extract(s) for s in sentences])

    def scan_dict():
        hits = []
        for s in sentences:
            for c in dict_clusters:
                if c in s:
                    hits.append(c)
        return hits

    t_scan = _time_ms(scan_dict)
    rows.append({"structure": "Trie trích cụm vs quét tuần tự từ điển",
                 "deque_ms": t_trie, "alt_ms": t_scan,
                 "note": "Trie đi theo tiền tố; quét đụng O(số cụm)"})
    return rows
