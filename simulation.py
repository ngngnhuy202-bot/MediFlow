"""Người 5 - Mô phỏng và đánh giá.

- simulate(patients, policy): mô phỏng sự kiện rời rạc bằng heap sự kiện.
  4 chính sách: FIFO, ưu tiên tĩnh, EDF, EDF + cân bằng tải.
- Bệnh nhân mức 4-5 có độ kiên nhẫn; chờ quá lâu -> bỏ về (LWBS), tính doanh thu mất.
- summarize(): chờ trung bình, p95, vi phạm SLA theo mức, LWBS, doanh thu mất/thực,
  mức sử dụng bác sĩ theo khoa.
- Lặp nhiều seed: trung bình, độ lệch chuẩn, hiệu số cặp + khoảng tin cậy 95%;
  độ nhạy với tải 0.8 / 1.0 / 1.2.
"""

from __future__ import annotations

import heapq
import math
import random
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .data import DEPARTMENTS, SLA_MINUTES
from .structures import PriorityQueue
from .triage import POLICY_KEYS

POLICIES = ["FIFO", "static", "EDF", "EDF_bal"]
POLICY_LABELS = {
    "FIFO": "FIFO (đến trước khám trước)",
    "static": "Ưu tiên tĩnh theo mức",
    "EDF": "EDF (hạn chót SLA)",
    "EDF_bal": "EDF + cân bằng tải",
}
PATIENCE = {4: 90.0, 5: 60.0}  # phút chờ tối đa chịu đựng của ca nhẹ


# ---------------------------------------------------------------------------
# 1. Mô phỏng sự kiện rời rạc
# ---------------------------------------------------------------------------

def simulate(patients: list[dict], policy: str = "EDF", seed: int = 0) -> dict:
    """Chạy một lần mô phỏng. Trả về records + tổng thô để summarize()."""
    rng = random.Random(seed)
    horizon = 480.0
    queue_by_dept: dict[str, PriorityQueue] = {}
    busy_until: dict[str, list[float]] = {}
    for code, info in DEPARTMENTS.items():
        queue_by_dept[code] = PriorityQueue(POLICY_KEYS[policy.replace("EDF_bal", "EDF")])
        busy_until[code] = [0.0] * info["doctors"]

    results: dict[str, dict] = {}
    events: list[tuple] = []
    seq = 0

    def push_event(t, kind, pid):
        nonlocal seq
        seq += 1
        heapq.heappush(events, (t, seq, kind, pid))

    for p in patients:
        results[p["id"]] = {**p, "wait": None, "served_at": None,
                            "status": "WAITING", "cancelled": False}
        push_event(p["arrival"], "arrive", p["id"])

    busy_time: dict[str, float] = defaultdict(float)
    lost = 0
    collected = 0.0

    def est_wait(dept: str) -> float:
        info = DEPARTMENTS[dept]
        return len(queue_by_dept[dept]) * info["avg_visit"] / info["doctors"]

    def assign_dept(pid: str) -> str:
        rec = results[pid]
        dept = rec["dept"]
        if policy == "EDF_bal" and rec["level"] <= 3:
            candidates = sorted(DEPARTMENTS, key=lambda d: est_wait(d))
            best = candidates[0]
            if est_wait(best) < est_wait(dept) - 10.0:
                return best
        return dept

    def dispatch(dept: str, now: float):
        info = DEPARTMENTS[dept]
        servers = busy_until[dept]
        # tìm server rảnh sớm nhất
        servers.sort()
        if not queue_by_dept[dept]:
            return
        if servers[0] > now:
            return
        patient = queue_by_dept[dept].pop()
        if patient is None:
            return
        rec = results[patient["id"]]
        start = max(now, servers[0])
        rec["wait"] = start - rec["arrival"]
        rec["served_at"] = start
        rec["status"] = "SERVED"
        duration = info["avg_visit"] * rng.uniform(0.85, 1.15)
        servers[0] = start + duration
        busy_time[dept] += duration
        push_event(start + duration, "done", rec["id"])
        nonlocal collected
        collected += info["base_fee"]

    while events:
        t, _, kind, pid = heapq.heappop(events)
        if t > horizon and kind != "done":
            break
        rec = results[pid]

        if kind == "arrive":
            dept = assign_dept(pid)
            rec["dept"] = dept
            queue_by_dept[dept].push(rec)
            if rec["level"] in PATIENCE:
                push_event(rec["arrival"] + PATIENCE[rec["level"]], "lwbs", pid)
            dispatch(dept, t)

        elif kind == "lwbs":
            if rec["status"] == "WAITING":
                dept = rec["dept"]
                queue_by_dept[dept].remove(pid)
                rec["status"] = "LWBS"
                rec["wait"] = PATIENCE[rec["level"]]
                lost += DEPARTMENTS[dept]["base_fee"]

        elif kind == "done":
            dept = rec["dept"]
            dispatch(dept, t)

    # BN còn kẹt trong hàng sau horizon coi như không phục vụ
    for rec in results.values():
        if rec["status"] == "WAITING":
            rec["status"] = "LEFT"
            lost += DEPARTMENTS[rec["dept"]]["base_fee"]

    return {"records": list(results.values()), "lost": lost,
            "collected": collected, "busy_time": dict(busy_time),
            "horizon": horizon}


# ---------------------------------------------------------------------------
# 2. Tổng hợp chỉ số
# ---------------------------------------------------------------------------

def summarize(run: dict) -> dict:
    records = run["records"]
    served = [r for r in records if r["status"] == "SERVED"]
    lwbs = [r for r in records if r["status"] in ("LWBS", "LEFT")]
    waits = [r["wait"] for r in served if r["wait"] is not None]
    waits_sorted = sorted(waits)
    p95 = waits_sorted[min(len(waits_sorted) - 1, int(0.95 * len(waits_sorted)))] \
        if waits_sorted else 0.0

    viol_by_level: dict[int, list[int]] = {l: [] for l in range(1, 6)}
    for r in served:
        viol_by_level[r["level"]].append(1 if r["wait"] > SLA_MINUTES[r["level"]] else 0)
    sla_rate = {l: (sum(v) / len(v) if v else 0.0) for l, v in viol_by_level.items()}

    util = {}
    for code, info in DEPARTMENTS.items():
        cap = info["doctors"] * run["horizon"]
        util[code] = min(1.0, run["busy_time"].get(code, 0.0) / cap)

    return {
        "n": len(records),
        "served": len(served),
        "lwbs": len(lwbs),
        "avg_wait": sum(waits) / len(waits) if waits else 0.0,
        "p95_wait": p95,
        "sla_violation_rate": sla_rate,
        "lost_revenue": run["lost"],
        "collected_revenue": run["collected"],
        "utilization": util,
    }


# ---------------------------------------------------------------------------
# 3. Thí nghiệm nhiều seed + độ nhạy tải + khoảng tin cậy 95% (hiệu số cặp)
# ---------------------------------------------------------------------------

def _mean(xs): return sum(xs) / len(xs) if xs else 0.0


def _std(xs):
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) if len(xs) > 1 else 0.0


def run_experiments(patient_factory, policies=None, seeds=20,
                    scales=(0.8, 1.0, 1.2)) -> dict:
    """patient_factory(seed, scale) -> danh sách BN.

    Trả về bảng kết� dạng list[dict] + thống kê mean/std + CI95 hiệu số cặp.
    """
    policies = policies or POLICIES
    rows = []
    for scale in scales:
        for policy in policies:
            waits, losts, lwbs_list, violations = [], [], [], []
            for seed in range(seeds):
                patients = patient_factory(seed=1000 + seed, rate_scale=scale)
                run = simulate(patients, policy=policy, seed=seed)
                s = summarize(run)
                waits.append(s["avg_wait"])
                losts.append(s["lost_revenue"])
                lwbs_list.append(s["lwbs"])
                violations.append(sum(s["sla_violation_rate"].values()) / 5)
            rows.append({
                "scale": scale, "policy": policy,
                "avg_wait_mean": _mean(waits), "avg_wait_std": _std(waits),
                "lost_mean": _mean(losts), "lost_std": _std(losts),
                "lwbs_mean": _mean(lwbs_list),
                "violation_mean": _mean(violations),
            })

    # Khoảng tin cậy 95% cho hiệu số cặp (EDF_bal trừ từng chính sách), tải 1.0
    ci = {}
    baseline = "EDF_bal"
    for policy in policies:
        if policy == baseline:
            continue
        diffs = []
        for seed in range(seeds):
            pb = patient_factory(seed=1000 + seed, rate_scale=1.0)
            rb = summarize(simulate(pb, policy=baseline, seed=seed))
            p2 = patient_factory(seed=1000 + seed, rate_scale=1.0)
            r2 = summarize(simulate(p2, policy=policy, seed=seed))
            diffs.append(rb["avg_wait"] - r2["avg_wait"])
        m, sd = _mean(diffs), _std(diffs)
        half = 1.96 * sd / math.sqrt(len(diffs))
        ci[policy] = {"mean_diff": m, "ci_low": m - half, "ci_high": m + half}
    return {"rows": rows, "ci95": ci}


# ---------------------------------------------------------------------------
# 4. Biểu đồ matplotlib
# ---------------------------------------------------------------------------

def fig_wait_by_level(runs_by_policy: dict[str, dict]) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    levels = list(range(1, 6))
    width = 0.2
    for i, (policy, run) in enumerate(runs_by_policy.items()):
        recs = [r for r in run["records"] if r["status"] == "SERVED"]
        ys = []
        for lvl in levels:
            ws = [r["wait"] for r in recs if r["level"] == lvl and r["wait"] is not None]
            ys.append(sum(ws) / len(ws) if ws else 0)
        ax.bar([lvl + (i - 1.5) * width for lvl in levels], ys, width,
               label=POLICY_LABELS[policy])
    ax.set_xlabel("Mức ưu tiên"); ax.set_ylabel("Thời gian chờ TB (phút)")
    ax.set_title("Thời gian chờ trung bình theo mức ưu tiên")
    ax.set_xticks(levels); ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_sla_violation(summaries: dict[str, dict]) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    levels = list(range(1, 6))
    width = 0.2
    for i, (policy, s) in enumerate(summaries.items()):
        ys = [s["sla_violation_rate"][l] * 100 for l in levels]
        ax.bar([lvl + (i - 1.5) * width for lvl in levels], ys, width,
               label=POLICY_LABELS[policy])
    ax.set_xlabel("Mức ưu tiên"); ax.set_ylabel("Tỷ lệ vi phạm SLA (%)")
    ax.set_title("Tỷ lệ vi phạm SLA theo mức")
    ax.set_xticks(levels); ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_lost_revenue(summaries: dict[str, dict]) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    names = [POLICY_LABELS[p] for p in summaries]
    lost = [summaries[p]["lost_revenue"] / 1e6 for p in summaries]
    colors = ["#a5d6a7", "#66bb6a", "#43a047", "#2e7d32"]
    ax.bar(names, lost, color=colors)
    ax.set_ylabel("Doanh thu mất (triệu VND)")
    ax.set_title("Doanh thu mất do bệnh nhân bỏ về (LWBS)")
    ax.tick_params(axis="x", rotation=15, labelsize=8)
    fig.tight_layout()
    return fig


def fig_sensitivity(exp_rows: list[dict]) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    scales = sorted({r["scale"] for r in exp_rows})
    for policy in POLICIES:
        ys = [next(r["avg_wait_mean"] for r in exp_rows
                   if r["policy"] == policy and r["scale"] == s) for s in scales]
        ax.plot(scales, ys, marker="o", label=POLICY_LABELS[policy])
    ax.set_xlabel("Hệ số tải"); ax.set_ylabel("Chờ trung bình (phút)")
    ax.set_title("Độ nhạy thời gian chờ theo tải (0.8 / 1.0 / 1.2)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig
