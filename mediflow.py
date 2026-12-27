"""MediFlow: phân luồng bệnh nhân (chỉ dùng học thuật, KHÔNG dùng cho người bệnh thật)."""
import csv, heapq, random, unicodedata
from bisect import bisect_left, bisect_right, insort
from collections import deque

# mã khoa: (số bác sĩ, phút khám TB, phí cơ bản)
KHOA = {"CC": (4, 25, 500000), "NOI": (3, 15, 150000), "TM": (2, 20, 300000),
        "HH": (2, 15, 200000), "TK": (2, 20, 300000), "CTCH": (2, 20, 250000), "TH": (2, 15, 200000)}
SLA = {1: 5, 2: 15, 3: 30, 4: 60, 5: 120}
# triệu chứng: (khoa gợi ý, điểm cộng)
TRIEU_CHUNG = {"ngung tho": ("CC", 10), "dau nguc": ("TM", 5), "kho tho": ("HH", 4),
    "co giat": ("TK", 6), "yeu nua nguoi": ("TK", 7), "gay xuong": ("CTCH", 3),
    "dau bung": ("TH", 2), "sot": ("NOI", 1), "ho": ("HH", 1), "dau dau": ("TK", 1)}

def chuan_hoa(s):
    s = unicodedata.normalize("NFD", s.lower().replace("đ", "d"))
    s = "".join(c for c in s if not unicodedata.combining(c))
    return " ".join("".join(c if c.isalnum() else " " for c in s).split())

class Trie:
    def __init__(self, words=()):
        self.root = {}
        for w in words: self.insert(w)
    def insert(self, word):
        node = self.root
        for c in word: node = node.setdefault(c, {})
        node["$"] = word
    def autocomplete(self, prefix):
        node = self.root
        for c in chuan_hoa(prefix):
            if c not in node: return []
            node = node[c]
        out, st = [], [node]
        while st:
            for k, v in st.pop().items():
                if k == "$": out.append(v)
                else: st.append(v)
        return sorted(out)
    def extract(self, text):
        s, out, i = chuan_hoa(text), [], 0
        while i < len(s):
            node, best, j = self.root, None, i
            while j < len(s) and s[j] in node:
                node = node[s[j]]; j += 1
                if "$" in node and (j == len(s) or s[j] == " "): best = node["$"]
            if best: out.append(best); i += len(best) + 1
            else:
                k = s.find(" ", i); i = len(s) if k < 0 else k + 1
        return out

TRIE = Trie(TRIEU_CHUNG)

def news2(rr=16, spo2=98, sbp=120, hr=75, temp=36.8, tinh=True):
    def band(x, table): return next(p for top, p in table if x <= top)
    inf = float("inf")
    return (band(rr, [(8,3),(11,1),(20,0),(24,2),(inf,3)])
        + band(spo2, [(91,3),(93,2),(95,1),(inf,0)])
        + band(sbp, [(90,3),(100,2),(110,1),(219,0),(inf,3)])
        + band(hr, [(40,3),(50,1),(90,0),(110,1),(130,2),(inf,3)])
        + band(temp, [(35,3),(36,1),(38,0),(39,1),(inf,2)]) + (0 if tinh else 3))

def triage(p):
    found = TRIE.extract(p.get("trieu_chung", ""))
    score = news2(**p.get("sinh_hieu", {})) + sum(TRIEU_CHUNG[w][1] for w in found)
    score += 2 if p["tuoi"] < 5 or p["tuoi"] > 75 else 0
    score += 2 if p.get("dau", 0) >= 7 else 1 if p.get("dau", 0) >= 4 else 0
    muc = 1 if score >= 9 else 2 if score >= 7 else 3 if score >= 5 else 4 if score >= 2 else 5
    khoa = "CC" if muc == 1 else max((TRIEU_CHUNG[w] for w in found), key=lambda x: x[1], default=("NOI", 0))[0]
    return {"muc": muc, "khoa": khoa, "diem": score}

# ---------- Cấu trúc dữ liệu ----------
def edf_key(p): return (p["den"] + SLA[p["muc"]], p["muc"], p["den"])

class PriorityQueue:
    """Heap + xóa lười theo số thứ tự."""
    def __init__(self, keyfn=edf_key):
        self.keyfn, self.heap, self.live, self.seq = keyfn, [], {}, 0
    def push(self, p):
        self.remove(p["ma"]); self.seq += 1
        self.live[p["ma"]] = self.seq
        heapq.heappush(self.heap, (self.keyfn(p), self.seq, p["ma"]))
    def remove(self, ma): return self.live.pop(ma, None) is not None
    def peek(self):
        while self.heap and self.live.get(self.heap[0][2]) != self.heap[0][1]:
            heapq.heappop(self.heap)
        return self.heap[0][2] if self.heap else None
    def pop(self):
        ma = self.peek()
        if ma: heapq.heappop(self.heap); del self.live[ma]
        return ma
    def __len__(self): return len(self.live)

# ---------- Tìm kiếm, sắp xếp ----------
def linear_search(a, v, key=lambda x: x):
    return next((i for i, x in enumerate(a) if key(x) == v), -1)

def binary_search(a, v, key=lambda x: x):  # a phải đã sắp xếp
    i = bisect_left(a, v, key=key)
    return i if i < len(a) and key(a[i]) == v else -1

def insertion_sort(a, key=lambda x: x):
    a = list(a)
    for i in range(1, len(a)):
        x, j = a[i], i - 1
        while j >= 0 and key(a[j]) > key(x): a[j+1] = a[j]; j -= 1
        a[j+1] = x
    return a

def merge_sort(a, key=lambda x: x):
    if len(a) < 2: return list(a)
    m = len(a) // 2
    l, r, out, i, j = merge_sort(a[:m], key), merge_sort(a[m:], key), [], 0, 0
    while i < len(l) and j < len(r):
        if key(r[j]) < key(l[i]): out.append(r[j]); j += 1
        else: out.append(l[i]); i += 1
    return out + l[i:] + r[j:]

# ---------- Bản đồ bệnh viện ----------
MAP = {"SANH": {"CC": 1, "NOI": 2, "TH": 3}, "NOI": {"TM": 2, "HH": 2},
       "TH": {"CTCH": 2}, "HH": {"TK": 3}, "TM": {"TK": 2}}

def dijkstra(src="SANH"):
    g = {}
    for u, es in MAP.items():
        for v, w in es.items():
            g.setdefault(u, {})[v] = w; g.setdefault(v, {})[u] = w
    d, h = {src: 0}, [(0, src)]
    while h:
        du, u = heapq.heappop(h)
        if du > d[u]: continue
        for v, w in g[u].items():
            if du + w < d.get(v, 1e9): d[v] = du + w; heapq.heappush(h, (du + w, v))
    return d

# ---------- Điều phối ----------
class MediFlow:
    def __init__(self):
        self.ho_so, self.dang_ky, self.undo_stack, self.den = {}, deque(), [], []
        self.q = {k: PriorityQueue() for k in KHOA}
    def register(self, p):
        if not p.get("ma") or "tuoi" not in p or "den" not in p: return "INVALID"
        if p["ma"] in self.ho_so: return "DUPLICATE"
        self.ho_so[p["ma"]] = dict(p); self.dang_ky.append(p["ma"])
        insort(self.den, (p["den"], p["ma"])); return "OK"
    def cho_uoc_tinh(self, k): return len(self.q[k]) * KHOA[k][1] / KHOA[k][0]
    def process_intake(self):
        if not self.dang_ky: return None
        p = self.ho_so[self.dang_ky.popleft()]
        p.update(triage(p))
        if p["muc"] >= 3:  # cân bằng tải với khoa Nội
            walk = dijkstra(); cost = lambda k: self.cho_uoc_tinh(k) + walk[k]
            if cost(p["khoa"]) - cost("NOI") > 10: p["khoa"] = "NOI"
        self.q[p["khoa"]].push(p); self.undo_stack.append(p["ma"]); return p["ma"]
    def undo(self):
        if not self.undo_stack: return None
        ma = self.undo_stack.pop()
        self.q[self.ho_so[ma]["khoa"]].remove(ma); self.dang_ky.appendleft(ma); return ma
    def call_next(self, k):
        ma = self.q[k].pop()
        if ma in self.undo_stack: self.undo_stack.remove(ma)
        return ma
    def lookup(self, ma): return self.ho_so.get(ma)
    def arrivals_between(self, a, b):
        return [m for _, m in self.den[bisect_left(self.den, (a, "")):bisect_right(self.den, (b, "~"))]]

# ---------- Tài chính ----------
class Billing:
    def __init__(self): self.hd, self.txn = {}, set()
    def make_invoice(self, ma, khoa, bhyt=0.8, them=0):
        tong = KHOA[khoa][2] + them; bh = round(tong * bhyt)
        self.hd[ma] = {"ma": ma, "tong": tong, "bhyt": bh, "tra": tong - bh, "da_tra": False}
        return self.hd[ma]
    def pay(self, ma, gd, tien):
        h = self.hd.get(ma)
        if not h: return "NOT_FOUND"
        if h["da_tra"]: return "ALREADY_PAID"
        if gd in self.txn: return "DUPLICATE_TXN"
        if tien != h["tra"]: return "AMOUNT_MISMATCH"
        h["da_tra"] = True; self.txn.add(gd)
        return "ALERT_LARGE" if tien >= 20_000_000 else "OK"
    def top_k(self, k):
        return heapq.nlargest(k, self.hd.values(), key=lambda h: h["tong"])

class SlidingMax:
    """Thời gian chờ lớn nhất trong cửa sổ; t chỉ được tăng."""
    def __init__(self, w=15): self.w, self.d = w, deque()
    def add(self, t, v):
        while self.d and self.d[-1][1] <= v: self.d.pop()
        self.d.append((t, v))
        while self.d[0][0] <= t - self.w: self.d.popleft()
        return self.d[0][1]

def export_csv(path, rows):
    if not rows: return
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)

# ---------- Mô phỏng ----------
def gen_patients(seed=1, rate_scale=1.0):
    r, t, out = random.Random(seed), 0.0, []
    while True:
        t += r.expovariate(rate_scale * (1.5 if 60 <= t < 180 else 0.875))
        if t >= 480: return out
        muc = r.choices([1,2,3,4,5], [3,10,27,35,25])[0]
        k = r.choice(list(KHOA))
        out.append({"ma": f"BN{len(out)+1:05d}", "den": t, "muc": muc, "khoa": k,
                    "kham": r.expovariate(1 / KHOA[k][1])})

def simulate(ps, policy="EDF"):
    keyfn = {"FIFO": lambda p: (p["den"],), "STATIC": lambda p: (p["muc"], p["den"]), "EDF": edf_key}[policy]
    by_id, waits = {p["ma"]: p for p in ps}, []
    for k, (n, _, _) in KHOA.items():
        q, free = PriorityQueue(keyfn), [0.0] * n
        arr, i = [p for p in ps if p["khoa"] == k], 0
        while i < len(arr) or len(q):
            t = free[0]
            if not len(q): t = max(t, arr[i]["den"])
            while i < len(arr) and arr[i]["den"] <= t: q.push(arr[i]); i += 1
            p = by_id[q.pop()]
            waits.append((p["muc"], t - p["den"]))
            heapq.heapreplace(free, t + p["kham"])
    return waits

def summarize(w):
    if not w: return {"cho_tb": 0, "vi_pham_sla": 0}
    return {"cho_tb": round(sum(x for _, x in w) / len(w), 1),
            "vi_pham_sla": round(100 * sum(x > SLA[m] for m, x in w) / len(w), 1)}

if __name__ == "__main__":
    assert triage({"tuoi": 40, "trieu_chung": "Ngừng thở!"})["muc"] == 1
    assert triage({"tuoi": 30, "trieu_chung": "ho nhẹ,"})["muc"] == 5
    m, b = MediFlow(), Billing()
    p = {"ma": "BN00001", "tuoi": 60, "den": 0, "trieu_chung": "Đau ngực, khó thở"}
    assert (m.register(p), m.register(p), m.undo()) == ("OK", "DUPLICATE", None)
    m.process_intake(); print(m.lookup("BN00001"))
    h = b.make_invoice("BN00001", m.lookup("BN00001")["khoa"])
    print(b.pay("BN00001", "GD1", h["tra"]), b.pay("BN00001", "GD2", h["tra"]))
    ps = gen_patients(42)
    for pol in ("FIFO", "STATIC", "EDF"): print(pol, summarize(simulate(ps, pol)))
