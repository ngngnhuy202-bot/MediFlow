# MediFlow — Hệ thống phân luồng bệnh nhân và điều phối chuyên khoa thông minh (bản Streamlit)

Bản đáp ứng đủ yêu cầu trong phân công nhóm: dữ liệu & thuật toán nền, cấu trúc dữ liệu
lõi, triage & điều phối, tài chính/CSV, mô phỏng & đánh giá. Giao diện màu xanh thiên nhiên,
dễ đọc, dễ thao tác qua menu sidebar.

> Lưu ý học thuật: thang điểm NEWS2 và quy tắc triage trong dự án chỉ để minh họa thuật toán,
> **không dùng cho người bệnh thật**.

## 1. Cài đặt và chạy

```bash
pip install -r requirements.txt
streamlit run app.py
```

Trên Google Colab:

```python
# !pip install streamlit -q
# !wget -q <link giải nén gói này>   # hoặc upload thư mục mediflow_streamlit
!streamlit run app.py & npx localtunnel --port 8501   # dùng public URL của Colab
```

Chạy kiểm thử lõi (không cần Streamlit):

```bash
python tests/test_core.py        # 64 kiểu kiểm thử
# hoặc: pytest tests/ -q
```

## 2. Cấu trúc mã

| Thư mục/file | Phân công | Nội dung chính |
| --- | --- | --- |
| `mediflow/data.py` | Người 1 | Hồ sơ BN (dict), bảng tham số 7 khoa, 2 tập chống trùng, 15 BN mẫu, `gen_patients(seed, rate_scale)`, tìm tuần tự/nhị phân/dict, insertion/merge sort ổn định |
| `mediflow/structures.py` | Người 2 | `PriorityQueue` heap (FIFO / tĩnh / EDF, xóa lười), `RegistrationQueue` (deque vs list.pop(0)), `UndoStack`, `Trie` + chuẩn hóa tiếng Việt, 36 cụm triệu chứng |
| `mediflow/triage.py` | Người 3 | `news2()`, `triage()`, lớp `MediFlow` (register / process_intake / undo / call_next / lookup / arrivals_between), cân bằng tải mức ≤ 3, đồ thị bệnh viện + Dijkstra |
| `mediflow/finance.py` | Người 4 | `make_invoice`, `pay` (6 trạng thái), `top_k` min-heap, `WaitMonitor` deque đơn điệu 15 phút, import/export CSV an toàn |
| `mediflow/simulation.py` | Người 5 | `simulate(patients, policy)` sự kiện rời rạc, 4 chính sách, LWBS cho mức 4–5, `summarize()`, 20 seed + CI95 hiệu số cặp, biểu đồ matplotlib |
| `mediflow/performance.py` | Đo đạc | Benchmark tìm kiếm (100/1.000/10.000), sắp xếp, deque/heap/Trie |
| `app.py` | Giao diện | Menu Streamlit 10 mục theo gợi ý Người 4 + Tổng quan, Hiệu năng, Sơ đồ bệnh viện |
| `tests/test_core.py` | Test | Rỗng / 1 phần tử / trùng khóa / mã không tồn tại; pop heap rỗng; cùng mức cùng giờ; hủy rồi pop; Trie; ngừng thở → M1, ho nhẹ → M5; trùng mã; undo rỗng; thanh toán lặp; BHYT 0/80/100%; top-k trùng; CSV rỗng/lỗi cột; mô phỏng rỗng/cùng mức/cùng seed |

## 3. Menu ứng dụng (khớp gợi ý mục Người 4)

1. **Đăng ký** — trả `OK / DUPLICATE / INVALID`; nút nạp 15 BN mẫu (có cặp trùng mã).
2. **Triage & điều phối** — NEWS2 trực tiếp, gợi ý triệu chứng bằng Trie, mức 1–5, khoa gợi ý, cân bằng tải.
3. **Gọi khám** — pop theo chính sách; biểu đồ thời gian chờ, deque đơn điệu 15 phút.
4. **Hoàn tác** — undo qua Stack; báo khi stack rỗng.
5. **Tra cứu** — tra theo dict; benchmark tuần tự/nhị phân/dict.
6. **Hóa đơn & thanh toán** — `make_invoice`, `pay()` với `OK, ALERT_LARGE, NOT_FOUND, ALREADY_PAID, DUPLICATE_TXN, AMOUNT_MISMATCH`.
7. **Top-k** — min-heap kích thước k, đối chiếu `sorted()`.
8. **Nhập CSV** — lọc dòng thiếu cột, số âm/không phải số, mã trùng.
9. **Xuất CSV** — tải file bệnh nhân / hóa đơn (ghi nguyên tử, không phá file gốc).
10. **Mô phỏng** — 4 chính sách trên cùng tập BN; chờ TB, p95, vi phạm SLA, LWBS, doanh thu mất/thực, sử dụng bác sĩ; thí nghiệm nhiều seed, độ nhạy tải 0.8/1.0/1.2, CI95.

## 4. Quy ước chung (mục 3 PDF)

- Mã khoa: `CC, NOI, TM, HH, TK, CTCH, TH`; mức 1 (khẩn) → 5; thời gian tính phút từ đầu ca (float); mã BN `BN00001`; tiền VND nguyên khi chia hóa đơn.
- Khóa EDF: `(hạn chót = giờ đến + SLA[mức], mức, giờ đến, số thứ tự, mã BN)`.
- SLA: M1 10′, M2 20′, M3 40′, M4 60′, M5 90′.
- Bộ lõi (`mediflow/`) không import Streamlit để dùng lại trong notebook/test.

## 5. Câu hỏi vấn đáp cần nắm (theo phân công)

- **N1:** vì sao tìm nhị phân đòi hỏi dữ liệu đã sắp xếp; insertion tốt nhất O(n) / trung bình O(n²); dict trung bình O(1).
- **N2:** vì sao dùng heap thay vì AVL; xóa lười là gì và tốn gì; hạn chót EDF giúp ca nhẹ không bị bỏ đói; Trie hơn dict ở điểm nào.
- **N3:** vì sao NEWS2 thay vì học máy cho đồ án; cân bằng tải chỉ cho mức nhẹ; Dijkstra O((V+E)log V), khác BFS ở trọng số không đều.
- **N4:** set chống trùng mã giao dịch; deque đơn điệu O(1) khấu hao; Top-k heap thắng `sorted()` khi k ≪ n.
- **N5:** mọi chính sách chạy cùng tập BN/khám để loại yếu tố may rủi; EDF có thể không hơn ưu tiên tĩnh về SLA nhưng giảm LWBS; CI95 là khoảng ước lượng có xác suất bao quát giá trị thật.
