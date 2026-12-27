"""Người 3 - Triage và điều phối.

- news2(): điểm cảnh báo sớm (thang điểm học thuật, KHÔNG dùng cho người bệnh thật).
- triage(): cộng điểm triệu chứng (Trie), tuổi cực đoan, mức đau -> mức 1..5 + khoa.
- MediFlow: register / process_intake / undo / call_next / lookup / arrivals_between.
- Cân bằng tải cho bệnh nhân mức <= 3; đồ thị bệnh viện + Dijkstra thời gian đi bộ.
"""

from __future__ import annotations

import heapq

from .data import (DEPARTMENTS, SLA_MINUTES, ID_PATTERN, DuplicateSets,
                   new_patient, arrivals_between)
from .structures import (PriorityQueue, RegistrationQueue, UndoStack,
                         build_symptom_trie, make_edf_key, static_key, fifo_key)

POLICY_KEYS = {
    "FIFO": fifo_key,
    "static": static_key,
    "EDF": make_edf_key(SLA_MINUTES),
}


# ---------------------------------------------------------------------------
# 1. NEWS2 (phiên bản rút gọn, phục vụ học thuật)
# ---------------------------------------------------------------------------

def _score_rr(x: int) -> int:
    if x <= 8: return 3
    if x <= 11: return 1
    if x <= 20: return 0
    if x <= 24: return 2
    return 3


def _score_spo2(x: int) -> int:
    if x <= 91: return 3
    if x <= 93: return 2
    if x <= 95: return 1
    return 0


def _score_sbp(x: int) -> int:
    if x <= 90: return 3
    if x <= 100: return 2
    if x <= 110: return 1
    if x <= 219: return 0
    return 3


def _score_pulse(x: int) -> int:
    if x <= 40: return 3
    if x <= 50: return 1
    if x <= 90: return 0
    if x <= 110: return 1
    if x <= 130: return 2
    return 3


def _score_consciousness(state: str) -> int:
    return {"alert": 0, "voice": 3, "pain": 3, "unresponsive": 3}.get(state, 3)


def _score_temp(x: float) -> int:
    if x <= 35.0: return 3
    if x <= 36.0: return 1
    if x <= 37.9: return 0
    return 2


def news2(rr: int, spo2: int, sbp: int, pulse: int,
          consciousness: str, temp: float) -> int:
    """Điểm NEWS2 tổng (0..20). Thang điểm chỉ phục vụ học thuật."""
    return (_score_rr(rr) + _score_spo2(spo2) + _score_sbp(sbp)
            + _score_pulse(pulse) + _score_consciousness(consciousness)
            + _score_temp(temp))


# ---------------------------------------------------------------------------
# 2. Triage: NEWS2 + triệu chứng (Trie) + tuổi + đau -> mức 1..5, khoa gợi ý
# ---------------------------------------------------------------------------

def _age_extra(age: int) -> int:
    if age <= 2 or age >= 75:
        return 2
    if age >= 65:
        return 1
    return 0


def _pain_extra(pain: int) -> int:
    if pain >= 7: return 2
    if pain >= 4: return 1
    return 0


def triage(patient: dict, trie=None) -> dict:
    """Quy ra mức 1->5 và khoa gợi ý.

    Điểm: NEWS2 + điểm nguy cơ triệu chứng + tuổi cực đoan + mức đau.
    """
    trie = trie or build_symptom_trie()
    v = patient["vitals"]
    n2 = news2(v["rr"], v["spo2"], v["sbp"], v["pulse"],
               v["consciousness"], v["temp"])

    symptom_risk = 0
    dept_votes: dict[str, int] = {}
    matched: list[str] = []
    raw_text = " ".join(patient.get("symptoms", []))
    for hit in trie.extract(raw_text):
        symptom_risk += hit["risk"]
        dept_votes[hit["dept"]] = dept_votes.get(hit["dept"], 0) + hit["risk"]
        matched.append(hit["cluster"])

    total = n2 + symptom_risk + _age_extra(patient["age"]) + _pain_extra(patient["pain"])

    if total >= 8: level = 1
    elif total >= 6: level = 2
    elif total >= 4: level = 3
    elif total >= 2: level = 4
    else: level = 5

    if dept_votes:
        dept = max(dept_votes.items(), key=lambda kv: kv[1])[0]
    else:
        dept = "CC" if level == 1 else "NOI"

    return {
        "news2": n2,
        "symptom_risk": symptom_risk,
        "age_extra": _age_extra(patient["age"]),
        "pain_extra": _pain_extra(patient["pain"]),
        "total": total,
        "level": level,
        "dept": dept,
        "matched": matched,
    }


# ---------------------------------------------------------------------------
# 3. MediFlow: đăng ký, điều phối, hoàn tác, tra cứu
# ---------------------------------------------------------------------------

class MediFlow:
    def __init__(self, policy: str = "EDF", trie=None):
        self.policy = policy
        self.trie = trie or build_symptom_trie()
        self.sets = DuplicateSets()
        self.registry: dict[str, dict] = {}
        self.reg_queue = RegistrationQueue()
        self.queue = PriorityQueue(POLICY_KEYS[policy])
        self.undo_stack = UndoStack()
        self.waiting: dict[str, int] = {code: 0 for code in DEPARTMENTS}
        self.served: list[dict] = []
        self.clock = 0.0

    # -- đăng ký -----------------------------------------------------------
    def register(self, profile: dict) -> str:
        """Trả về OK / DUPLICATE / INVALID."""
        pid = profile.get("id", "")
        if not ID_PATTERN.match(pid):
            return "INVALID"
        if not isinstance(profile.get("age"), int) or not (1 <= profile["age"] <= 120):
            return "INVALID"
        if not isinstance(profile.get("vitals"), dict):
            return "INVALID"
        if self.sets.has_patient(pid):
            return "DUPLICATE"
        patient = new_patient(
            pid=pid, age=profile["age"], symptoms=profile.get("symptoms", []),
            vitals=profile["vitals"], pain=profile.get("pain", 0),
            bhyt=profile.get("bhyt", 0.8), arrival=profile.get("arrival", self.clock),
        )
        self.registry[pid] = patient
        self.reg_queue.enqueue(patient)
        self.sets.add_patient(pid)
        patient["status"] = "REGISTERED"
        return "OK"

    # -- điều phối ---------------------------------------------------------
    def process_intake(self, pid: str) -> dict | None:
        """Chạy triage, gán mức/khoa, đẩy vào hàng đợi chính sách; ghi undo."""
        patient = self.registry.get(pid)
        if patient is None:
            return None
        result = triage(patient, self.trie)
        prev = {"level": patient.get("level"), "dept": patient.get("dept"),
                "status": patient.get("status")}
        patient["level"] = result["level"]
        patient["dept"] = result["dept"]
        patient["triage"] = result
        patient["status"] = "WAITING"
        self.queue.push(patient)
        self.waiting[result["dept"]] += 1
        self.undo_stack.push({"action": "intake", "pid": pid, "prev": prev,
                              "dept": result["dept"]})
        return patient

    def undo(self) -> dict | None:
        """Hoàn tác thao tác điều phối gần nhất (xóa lười khỏi heap)."""
        record = self.undo_stack.pop()
        if record is None:
            return None
        patient = self.registry[record["pid"]]
        self.queue.remove(patient["id"])
        self.waiting[record["dept"]] = max(0, self.waiting[record["dept"]] - 1)
        patient["level"] = record["prev"]["level"]
        patient["dept"] = record["prev"]["dept"]
        patient["status"] = record["prev"]["status"]
        return patient

    def estimated_wait(self, dept: str) -> float:
        """Chờ ước tính = số người đang chờ * thời gian khám TB / số bác sĩ."""
        info = DEPARTMENTS[dept]
        return self.waiting[dept] * info["avg_visit"] / info["doctors"]

    def try_balance(self, patient: dict, gap_minutes: float = 10.0) -> dict:
        """Cân bằng tải: chỉ áp dụng cho mức <= 3 (ca nhẹ).

        So sánh (chờ ước tính + đi bộ) giữa khoa gợi ý và khoa thay thế;
        chuyển nếu khoa thay thế chờ ít hơn ít nhất ``gap_minutes``.
        """
        if patient["level"] > 3:
            return {"balanced": False, "reason": "Chỉ cân bằng cho mức 3 trở xuống"}
        cur = patient["dept"]
        cur_wait = self.estimated_wait(cur)
        best = None
        for alt, info in DEPARTMENTS.items():
            if alt == cur:
                continue
            alt_wait = self.waiting[alt] * info["avg_visit"] / info["doctors"]
            if cur_wait - alt_wait > gap_minutes:
                if best is None or alt_wait < best[1]:
                    best = (alt, alt_wait)
        if best:
            old = patient["dept"]
            self.waiting[old] = max(0, self.waiting[old] - 1)
            patient["dept"] = best[0]
            self.waiting[best[0]] += 1
            return {"balanced": True, "from": old, "to": best[0],
                    "wait_from": round(cur_wait, 1), "wait_to": round(best[1], 1)}
        return {"balanced": False, "reason": "Không khoa nào chờ ít hơn 10 phút"}

    def call_next(self) -> dict | None:
        """Lấy bệnh nhân kế tiếp theo chính sách đang dùng."""
        patient = self.queue.pop()
        if patient is None:
            return None
        dept = patient["dept"]
        self.waiting[dept] = max(0, self.waiting[dept] - 1)
        info = DEPARTMENTS[dept]
        patient["wait_est"] = round(self.estimated_wait(dept) + info["avg_visit"], 1)
        patient["status"] = "CALLED"
        self.served.append(patient)
        self.clock = max(self.clock, patient["arrival"]) + info["avg_visit"]
        return patient

    # -- tra cứu -----------------------------------------------------------
    def lookup(self, pid: str) -> dict | None:
        return self.registry.get(pid)

    def arrivals_between(self, t1: float, t2: float) -> list[dict]:
        return arrivals_between(list(self.registry.values()), t1, t2)

    def waiting_list(self) -> list[dict]:
        """Ảnh chụp hàng đợi hiện tại (đã sắp theo khóa chính sách)."""
        items = [p for _, _, p in self.queue._heap]
        keyfn = POLICY_KEYS[self.policy]
        items.sort(key=lambda p: keyfn(p, 0))
        return items


# ---------------------------------------------------------------------------
# 4. Đồ thị sơ đồ bệnh viện + Dijkstra thời gian đi bộ từ sảnh
# ---------------------------------------------------------------------------

class HospitalGraph:
    def __init__(self):
        self.edges: dict[str, list[tuple[str, float]]] = {}

    def add_room(self, name: str) -> None:
        self.edges.setdefault(name, [])

    def add_corridor(self, a: str, b: str, minutes: float) -> None:
        self.add_room(a)
        self.add_room(b)
        self.edges[a].append((b, minutes))
        self.edges[b].append((a, minutes))

    def dijkstra(self, start: str) -> tuple[dict, dict]:
        dist = {start: 0.0}
        prev: dict[str, str | None] = {}
        heap = [(0.0, start)]
        while heap:
            d, node = heapq.heappop(heap)
            if d > dist.get(node, float("inf")):
                continue
            for nb, w in self.edges[node]:
                nd = d + w
                if nd < dist.get(nb, float("inf")):
                    dist[nb] = nd
                    prev[nb] = node
                    heapq.heappush(heap, (nd, nb))
        return dist, prev

    def shortest_path(self, start: str, goal: str) -> tuple[list[str], float]:
        dist, prev = self.dijkstra(start)
        if goal not in dist:
            return [], float("inf")
        path = [goal]
        while path[-1] != start:
            path.append(prev[path[-1]])
        path.reverse()
        return path, dist[goal]


def default_hospital_graph() -> HospitalGraph:
    """Sơ đồ giả lập: sảnh trung tâm nối tới các khoa."""
    g = HospitalGraph()
    g.add_corridor("Sanh", "CC", 1.5)
    g.add_corridor("Sanh", "NOI", 2.5)
    g.add_corridor("Sanh", "TM", 3.0)
    g.add_corridor("Sanh", "HH", 3.5)
    g.add_corridor("Sanh", "TK", 5.0)
    g.add_corridor("Sanh", "CTCH", 4.0)
    g.add_corridor("Sanh", "TH", 2.0)
    g.add_corridor("NOI", "TM", 2.0)
    g.add_corridor("HH", "TM", 2.5)
    g.add_corridor("CC", "TK", 3.0)
    return g
