"""Người 2 - Cấu trúc dữ liệu lõi.

- PriorityQueue (heap) nhận hàm tạo khóa: FIFO, ưu tiên tĩnh, EDF.
- Hàng đợi đăng ký bằng deque (FIFO); đo so với list.pop(0).
- Stack lưu thao tác điều phối để hoàn tác (undo).
- Trie: chèn cụm triệu chứng, gợi ý theo tiền tố, nhận diện cụm trong câu
  (khớp dài nhất, đúng ranh giới từ); chuẩn hóa bỏ dấu tiếng Việt + dấu câu.
"""

from __future__ import annotations

import heapq
import re
import unicodedata
from collections import deque

from .data import SLA_MINUTES


# ---------------------------------------------------------------------------
# 1. PriorityQueue (heap) với hàm tạo khóa
# ---------------------------------------------------------------------------

def fifo_key(patient: dict, seq: int) -> tuple:
    """FIFO: đến trước khám trước."""
    return (patient["arrival"], seq)


def static_key(patient: dict, seq: int) -> tuple:
    """Ưu tiên tĩnh: mức nhỏ hơn khẩn hơn; cùng mức thì theo giờ đến."""
    return (patient["level"], patient["arrival"], seq)


def make_edf_key(sla: dict | None = None):
    """EDF (Earliest Deadline First): hạn chót = giờ đến + SLA của mức.

    Khóa: (hạn chót, mức, giờ đến, số thứ tự, mã BN). Số thứ tự tăng dần
    để hai khóa trùng vẫn đúng thứ tự đến; ca nhẹ không bị bỏ đói vì
    hạn chót của nó sớm sẽ nổi lên đỉnh heap dù mức cao.
    """
    sla = sla or SLA_MINUTES

    def edf_key(patient: dict, seq: int) -> tuple:
        deadline = patient["arrival"] + sla[patient["level"]]
        return (deadline, patient["level"], patient["arrival"], seq, patient["id"])

    return edf_key


class PriorityQueue:
    """Heap nhỏ nhất (min-heap) khái quát hóa qua ``keyfn``.

    Hỗ trợ xóa lười (lazy delete): đánh dấu theo số thứ tự chứ không theo
    mã BN, để bệnh nhân bị hoàn tác rồi điều phối lại không bị nhầm.
    """

    def __init__(self, keyfn):
        self.keyfn = keyfn
        self._heap: list[tuple] = []
        self._removed: set[int] = set()
        self._pid_seq: dict[str, int] = {}
        self._seq = 0

    def push(self, patient: dict) -> None:
        self._seq += 1
        seq = self._seq
        key = self.keyfn(patient, seq)
        heapq.heappush(self._heap, (key, seq, patient))
        self._pid_seq[patient["id"]] = seq

    def _clean(self) -> None:
        while self._heap and self._heap[0][1] in self._removed:
            _, seq, _ = heapq.heappop(self._heap)
            self._removed.discard(seq)

    def pop(self) -> dict | None:
        """Lấy bệnh nhân ưu tiên cao nhất; trả None nếu hàng rỗng."""
        self._clean()
        if not self._heap:
            return None
        _, seq, patient = heapq.heappop(self._heap)
        self._pid_seq.pop(patient["id"], None)
        return patient

    def peek(self) -> dict | None:
        self._clean()
        return self._heap[0][2] if self._heap else None

    def remove(self, patient_id: str) -> bool:
        """Xóa lười: đánh dấu số thứ tự; sẽ bị loại khi pop."""
        seq = self._pid_seq.get(patient_id)
        if seq is None:
            return False
        self._removed.add(seq)
        self._pid_seq.pop(patient_id, None)
        return True

    def active_ids(self) -> set[str]:
        return {pid for pid, seq in self._pid_seq.items() if seq not in self._removed}

    def __len__(self) -> int:
        self._clean()
        return len(self._heap)


# ---------------------------------------------------------------------------
# 2. Hàng đợi đăng ký: deque FIFO (đối chiếu list.pop(0))
# ---------------------------------------------------------------------------

class RegistrationQueue:
    """Hàng đợi đăng ký bằng ``deque``: pop(0) O(1) thay vì O(n)."""

    def __init__(self):
        self._q: deque = deque()

    def enqueue(self, patient: dict) -> None:
        self._q.append(patient)

    def dequeue(self) -> dict | None:
        return self._q.popleft() if self._q else None

    def __len__(self) -> int:
        return len(self._q)

    def snapshot(self) -> list[dict]:
        return list(self._q)


class ListQueue:
    """Bản dùng list + pop(0) để đo so sánh (O(n) mỗi lần xóa đầu)."""

    def __init__(self):
        self._q: list = []

    def enqueue(self, patient: dict) -> None:
        self._q.append(patient)

    def dequeue(self) -> dict | None:
        return self._q.pop(0) if self._q else None

    def __len__(self) -> int:
        return len(self._q)


# ---------------------------------------------------------------------------
# 3. Stack hoàn tác
# ---------------------------------------------------------------------------

class UndoStack:
    """Stack LIFO lưu bản ghi thao tác điều phối để undo."""

    def __init__(self):
        self._items: list[dict] = []

    def push(self, record: dict) -> None:
        self._items.append(record)

    def pop(self) -> dict | None:
        return self._items.pop() if self._items else None

    def peek(self) -> dict | None:
        return self._items[-1] if self._items else None

    def __len__(self) -> int:
        return len(self._items)

    def clear(self) -> None:
        self._items.clear()


# ---------------------------------------------------------------------------
# 4. Trie triệu chứng + chuẩn hóa tiếng Việt
# ---------------------------------------------------------------------------

_DIACRITICS = {
    "à": "a", "á": "a", "ạ": "a", "ả": "a", "ã": "a", "ă": "a", "ắ": "a",
    "ằ": "a", "ặ": "a", "ẳ": "a", "ẵ": "a", "â": "a", "ấ": "a", "ầ": "a",
    "ậ": "a", "ẩ": "a", "ẫ": "a",
    "è": "e", "é": "e", "ẹ": "e", "ẻ": "e", "ẽ": "e", "ê": "e", "ế": "e",
    "ề": "e", "ệ": "e", "ể": "e", "ễ": "e",
    "ì": "i", "í": "i", "ị": "i", "ỉ": "i", "ĩ": "i",
    "ò": "o", "ó": "o", "ọ": "o", "ỏ": "o", "õ": "o", "ô": "o", "ố": "o",
    "ồ": "o", "ộ": "o", "ổ": "o", "ỗ": "o", "ơ": "o", "ớ": "o", "ờ": "o",
    "ợ": "o", "ở": "o", "ỡ": "o",
    "ù": "u", "ú": "u", "ụ": "u", "ủ": "u", "ũ": "u", "ư": "u", "ứ": "u",
    "ừ": "u", "ự": "u", "ử": "u", "ữ": "u",
    "ỳ": "y", "ý": "y", "ỵ": "y", "ỷ": "y", "ỹ": "y",
    "đ": "d",
}


def normalize_vietnamese(text: str) -> str:
    """Chuẩn hóa: lowercase, bỏ dấu tiếng Việt, đ -> d, mọi dấu câu -> khoảng trắng,
    gập khoảng trắng. Lỗi hay gặp: câu có dấu phẩy sau từ cuối nên không khớp
    -> thay mọi ký tự không phải chữ/số bằng khoảng trắng.
    """
    text = text.lower().strip()
    text = "".join(_DIACRITICS.get(ch, ch) for ch in text)
    # Bỏ mọi dấu thanh còn sót (nếu có) qua NFD
    text = "".join(c for c in unicodedata.normalize("NFD", text)
                   if not unicodedata.combining(c))
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


class _TrieNode:
    __slots__ = ("children", "value")

    def __init__(self):
        self.children: dict[str, _TrieNode] = {}
        self.value: tuple | None = None  # (cluster, dept, risk)


class Trie:
    """Trie cụm triệu chứng: insert / autocomplete(prefix) / extract(câu)."""

    def __init__(self):
        self.root = _TrieNode()
        self.clusters: list[str] = []

    def insert(self, cluster: str, dept: str, risk: int) -> None:
        norm = normalize_vietnamese(cluster)
        node = self.root
        for ch in norm:
            node = node.children.setdefault(ch, _TrieNode())
        node.value = (cluster, dept, risk)
        if cluster not in self.clusters:
            self.clusters.append(cluster)

    def autocomplete(self, prefix: str) -> list[str]:
        """Gợi ý cụm theo tiền tố (đã chuẩn hóa)."""
        norm = normalize_vietnamese(prefix)
        node = self.root
        for ch in norm:
            if ch not in node.children:
                return []
            node = node.children[ch]
        results: list[str] = []

        def _walk(n: _TrieNode):
            if n.value:
                results.append(n.value[0])
            for child in n.children.values():
                _walk(child)

        _walk(node)
        return results

    def extract(self, text: str) -> list[dict]:
        """Trích cụm trong câu: khớp dài nhất, đúng ranh giới từ.

        Trả về danh sách {cluster, dept, risk, start, length}.
        """
        norm = normalize_vietnamese(text)
        n = len(norm)
        matches: list[dict] = []
        i = 0
        while i < n:
            if norm[i] == " ":
                i += 1
                continue
            # Ranh giới trái: đầu chuỗi hoặc sau khoảng trắng
            longest: dict | None = None
            node = self.root
            j = i
            while j < n:
                ch = norm[j]
                if ch not in node.children:
                    break
                node = node.children[ch]
                # Ranh giới phải: cuối chuỗi hoặc trước khoảng trắng
                if node.value and (j + 1 == n or norm[j + 1] == " "):
                    cluster, dept, risk = node.value
                    longest = {"cluster": cluster, "dept": dept, "risk": risk,
                               "start": i, "length": j - i + 1}
                j += 1
            if longest:
                matches.append(longest)
                i += longest["length"]
            else:
                i += 1
        return matches


# ---------------------------------------------------------------------------
# 5. Từ điển triệu chứng: 36 cụm, mỗi cụm gắn khoa gợi ý + điểm nguy cơ cộng thêm
# ---------------------------------------------------------------------------

def build_symptom_trie() -> Trie:
    entries = [
        # (cụm, khoa, điểm nguy cơ cộng thêm)
        ("đau ngực", "TM", 3), ("tức ngực", "TM", 2), ("huyết áp cao", "TM", 2),
        ("khó thở", "HH", 3), ("thở nhanh", "HH", 2), ("khó thở nhẹ", "HH", 1),
        ("ho", "HH", 1), ("ho khan", "HH", 1), ("sốt", "CC", 1),
        ("sốt nhẹ", "TH", 1), ("sốt cao", "CC", 2),
        ("đầu đau", "TK", 2), ("đau đầu", "TK", 2), ("chóng mặt", "CC", 2),
        ("choáng váng", "CC", 2), ("lơ mơ", "TK", 3), ("lú lẫn", "TK", 3),
        ("hôn mê", "CC", 4), ("co giật", "CC", 4),
        ("đau bụng", "NOI", 2), ("đau bụng dữ dội", "NOI", 3), ("tiêu chảy", "NOI", 1),
        ("nôn mửa", "NOI", 2), ("khó tiêu", "NOI", 1),
        ("đau khớp", "CTCH", 2), ("đau lưng", "CTCH", 1), ("trầy xước", "CTCH", 1),
        ("gãy xương", "CTCH", 3), ("đau vai", "CTCH", 1),
        ("sổ mũi", "TH", 1), ("hắt hơi", "TH", 1), ("đau họng", "TH", 1),
        ("chảy máu mũi", "TH", 1), ("đau răng", "TH", 1), ("đau tai", "TH", 1),
        ("mệt mỏi", "NOI", 1), ("tiểu buốt", "NOI", 1), ("khó nuốt", "TH", 1),
    ]
    trie = Trie()
    for cluster, dept, risk in entries:
        trie.insert(cluster, dept, risk)
    return trie
