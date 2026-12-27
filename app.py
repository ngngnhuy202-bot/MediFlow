"""MediFlow - Hệ thống phân luồng bệnh nhân và điều phối chuyên khoa thông minh.

Bản Streamlit (đủ yêu cầu theo phân công nhóm).

Chạy:
    pip install -r requirements.txt
    streamlit run app.py

Menu (theo mục gợi ý của Người 4 trong PDF):
    1 Đăng ký | 2 Triage & điều phối | 3 Gọi khám | 4 Hoàn tác | 5 Tra cứu
    6 Hóa đơn & thanh toán | 7 Top-k | 8 Nhập CSV | 9 Xuất CSV | 10 Chạy mô phỏng
Ngoài ra: Tổng quan, Hiệu năng thuật toán, Sơ đồ bệnh viện.
"""

from __future__ import annotations

import io
import tempfile
import os

import pandas as pd
import streamlit as st

from mediflow.data import (DEPARTMENTS, DEPT_NAMES, SLA_MINUTES, LEVEL_LABELS,
                            sample_patients, gen_patients)
from mediflow.structures import build_symptom_trie
from mediflow.finance import (Finance, top_k, top_k_builtin, WaitMonitor,
                              export_csv, import_csv, PATIENT_FIELDS, INVOICE_FIELDS)
from mediflow.triage import (MediFlow, news2, triage, default_hospital_graph,
                              POLICY_KEYS)
from mediflow.simulation import (simulate, summarize, run_experiments, POLICIES,
                                  POLICY_LABELS, fig_wait_by_level, fig_sla_violation,
                                  fig_lost_revenue, fig_sensitivity)
from mediflow import performance

# ---------------------------------------------------------------------------
# Cấu hình & giao diện xanh thiên nhiên
# ---------------------------------------------------------------------------

st.set_page_config(page_title="MediFlow - Phân luồng bệnh nhân",
                   page_icon="🌿", layout="wide",
                   initial_sidebar_state="expanded")

st.markdown("""
<style>
:root {
  --green-900:#1b5e20; --green-700:#2e7d32; --green-600:#388e3c;
  --green-500:#43a047; --green-300:#81c784; --green-100:#e8f5e9;
  --sand:#f1f8e9; --earth:#6d4c41;
}
.stApp { background: linear-gradient(180deg,#f3f9f0 0%, #eef6ea 100%); }
h1,h2,h3 { color: var(--green-900) !important; }
[data-testid="stSidebar"] { background: var(--green-100); }
[data-testid="stSidebar"] .stRadio label { color: var(--green-900); font-weight:600; }
.stButton > button {
  background: var(--green-600); color:#fff; border:none; border-radius:10px;
  padding:0.45rem 1.1rem; font-weight:600;
}
.stButton > button:hover { background: var(--green-700); }
div[data-testid="stMetric"] {
  background:#fff; border:1px solid #c8e6c9; border-radius:12px;
  padding:0.7rem 1rem; box-shadow:0 2px 6px rgba(27,94,32,.08);
}
.badge-ok { color:#1b5e20; font-weight:700; }
.badge-warn { color:#e65100; font-weight:700; }
.badge-err { color:#b71c1c; font-weight:700; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Trạng thái phiên
# ---------------------------------------------------------------------------

def init_state():
    if "flow" not in st.session_state:
        st.session_state.flow = MediFlow(policy="EDF")
    if "fin" not in st.session_state:
        st.session_state.fin = Finance()
    if "monitor" not in st.session_state:
        st.session_state.monitor = WaitMonitor()
    if "monitor_log" not in st.session_state:
        st.session_state.monitor_log = []
    if "last_called" not in st.session_state:
        st.session_state.last_called = None


init_state()


def rebuild_flow(policy: str):
    """Đổi chính sách mà giữ lại hồ sơ đã đăng ký."""
    old = st.session_state.flow
    new = MediFlow(policy=policy)
    new.registry = old.registry
    new.sets = old.sets
    for rec in old.registry.values():
        if rec.get("status") == "WAITING":
            new.queue.push(rec)
            new.waiting[rec["dept"]] += 1
        new.served.extend(old.served)
    st.session_state.flow = new


# ---------------------------------------------------------------------------
# Tiện ích hiển thị
# ---------------------------------------------------------------------------

LEVEL_COLOR = {1: "#c62828", 2: "#ef6c00", 3: "#f9a825", 4: "#7cb342", 5: "#2e7d32"}
PAY_BADGE = {
    "OK": ("Thanh toán thành công", "success"),
    "ALERT_LARGE": ("Cảnh báo: hóa đơn lớn (>= 20 triệu) - cần duyệt", "warning"),
    "NOT_FOUND": ("Không tìm thấy hóa đơn", "error"),
    "ALREADY_PAID": ("Hóa đơn đã thanh toán", "warning"),
    "DUPLICATE_TXN": ("Mã giao dịch đã dùng (chống trùng bằng set)", "error"),
    "AMOUNT_MISMATCH": ("Số tiền không khớp phần bệnh nhân trả", "error"),
}
REG_BADGE = {"OK": ("Đăng ký thành công", "success"),
             "DUPLICATE": ("Trùng mã định danh", "warning"),
             "INVALID": ("Dữ liệu không hợp lệ (sai mã/thiếu trường)", "error")}


def registry_df() -> pd.DataFrame:
    rows = []
    for p in st.session_state.flow.registry.values():
        rows.append({
            "Mã BN": p["id"], "Tuổi": p["age"], "Triệu chứng": ", ".join(p["symptoms"]),
            "Mức": p["level"], "Khoa": DEPT_NAMES.get(p["dept"], p["dept"]),
            "Đau": p["pain"], "BHYT": f"{int(p['bhyt']*100)}%",
            "Giờ đến (phút)": p["arrival"], "Trạng thái": p["status"],
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# View: Tổng quan
# ---------------------------------------------------------------------------

def view_overview():
    st.header("🌿 MediFlow - Phân luồng & điều phối chuyên khoa thời gian thực")
    st.caption("Hệ thống học thuật: thang điểm NEWS2 và triage chỉ dùng để minh họa, "
               "không dùng cho người bệnh thật.")
    flow = st.session_state.flow
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Đã đăng ký", len(flow.registry))
    c2.metric("Đang chờ", len(flow.queue))
    c3.metric("Đã gọi khám", len(flow.served))
    c4.metric("Thao tác có thể undo", len(flow.undo_stack))

    st.subheader("Bảng tham số 7 khoa")
    df = pd.DataFrame([
        {"Mã khoa": code, "Khoa": info["name"], "Bác sĩ": info["doctors"],
         "Khám TB (phút)": info["avg_visit"], "Phí cơ bản (VND)": info["base_fee"]}
        for code, info in DEPARTMENTS.items()
    ])
    st.dataframe(df, use_container_width=True, hide_index=True)

    st.subheader("SLA chờ tối đa theo mức (phút) - dùng cho hạn chót EDF")
    st.dataframe(pd.DataFrame(
        [{"Mức": l, "Nhãn": LEVEL_LABELS[l], "SLA (phút)": SLA_MINUTES[l]}
         for l in range(1, 6)]), use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# View 1: Đăng ký
# ---------------------------------------------------------------------------

def view_register():
    st.subheader("① Đăng ký bệnh nhân")
    flow = st.session_state.flow
    trie = build_symptom_trie()
    col1, col2 = st.columns(2)
    with col1:
        pid = st.text_input("Mã bệnh nhân (BN00001)", "BN00016")
        age = st.number_input("Tuổi", 1, 120, 40)
        symptoms = st.text_input("Triệu chứng (cách nhau bởi dấu phẩy)", "ho, sốt nhẹ")
        pain = st.slider("Mức đau (0-10)", 0, 10, 2)
        bhyt = st.selectbox("Tỷ lệ BHYT chi trả", [0.0, 0.8, 1.0],
                            format_func=lambda x: f"{int(x*100)}%")
        arrival = st.number_input("Giờ đến (phút từ đầu ca)", 0.0, 480.0,
                                  float(flow.clock), step=1.0)
    with col2:
        st.markdown("**Sinh hiệu (NEWS2)**")
        rr = st.number_input("Nhịp thở (lần/phút)", 0, 60, 16)
        spo2 = st.number_input("SpO2 (%)", 70, 100, 98)
        sbp = st.number_input("Huyết áp tâm thu (mmHg)", 60, 260, 120)
        pulse = st.number_input("Mạch (lần/phút)", 30, 180, 76)
        consciousness = st.selectbox("Tỉnh táo", ["alert", "voice", "pain", "unresponsive"],
                                     format_func=lambda x: {"alert": "Tỉnh táo", "voice": "Đáp ứng lời",
                                                            "pain": "Đáp ứng đau", "unresponsive": "Hôn mê"}[x])
        temp = st.number_input("Nhiệt độ (°C)", 30.0, 42.0, 36.6, step=0.1)
        n2 = news2(rr, spo2, sbp, pulse, consciousness, temp)
        st.info(f"Điểm NEWS2 hiện tại: **{n2}**")
        suggestions = trie.autocomplete(symptoms.strip().split(",")[0])
        if suggestions:
            st.caption("Gợi ý cụm triệu chứng: " + ", ".join(suggestions[:8]))

    if st.button("Đăng ký", type="primary"):
        profile = {"id": pid.strip(), "age": int(age),
                   "symptoms": [s.strip() for s in symptoms.split(",") if s.strip()],
                   "pain": int(pain), "bhyt": float(bhyt), "arrival": float(arrival),
                   "vitals": {"rr": rr, "spo2": spo2, "sbp": sbp, "pulse": pulse,
                              "consciousness": consciousness, "temp": temp}}
        status = flow.register(profile)
        msg, kind = REG_BADGE[status]
        getattr(st, kind)(f"{status}: {msg}")

    c1, c2 = st.columns(2)
    if c1.button("Nạp 15 bệnh nhân mẫu (có cặp trùng mã)"):
        results = []
        for p in sample_patients():
            r = flow.register(p)
            results.append((p["id"], r))
        df = pd.DataFrame(results, columns=["Mã BN", "Trạng thái"])
        st.dataframe(df, use_container_width=True, hide_index=True)
    if c2.button("Xóa phiên làm việc"):
        st.session_state.clear()
        st.rerun()

    st.subheader("Sổ đăng ký")
    st.dataframe(registry_df(), use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# View 2: Triage & điều phối
# ---------------------------------------------------------------------------

def view_triage():
    st.subheader("② Triage (NEWS2 + Trie triệu chứng) và điều phối")
    flow = st.session_state.flow
    policy_labels = {"FIFO": "FIFO (đến trước khám trước)",
                     "static": "Ưu tiên tĩnh theo mức",
                     "EDF": "EDF (hạn chót SLA)"}
    policy = st.selectbox("Chính sách hàng đợi", list(POLICY_KEYS),
                           format_func=lambda x: policy_labels[x])
    if policy != flow.policy:
        rebuild_flow(policy)

    candidates = [p["id"] for p in flow.registry.values() if p["status"] == "REGISTERED"]
    if not candidates:
        st.warning("Chưa có bệnh nhân đã đăng ký. Hãy nạp dữ liệu mẫu ở mục ①.")
        return
    pid = st.selectbox("Chọn bệnh nhân chưa triage", candidates)
    patient = flow.lookup(pid)
    col1, col2 = st.columns(2)
    with col1:
        st.json({k: patient[k] for k in ("id", "age", "symptoms", "vitals", "pain", "bhyt")})
    with col2:
        r = triage(patient, flow.trie)
        st.markdown(f"**Điểm NEWS2:** {r['news2']}")
        st.markdown(f"**Điểm triệu chứng (Trie):** {r['symptom_risk']}")
        st.markdown(f"**Tuổi cực đoan:** +{r['age_extra']} | **Mức đau:** +{r['pain_extra']}")
        st.markdown(f"**Tổng điểm:** {r['total']}")
        color = {1: "#c62828", 2: "#ef6c00", 3: "#f9a825",
                 4: "#7cb342", 5: "#2e7d32"}[r["level"]]
        st.markdown(f"**Mức phân luồng:** <span style='color:{color};font-weight:700'>"
                    f"M{r['level']}</span> - {LEVEL_LABELS[r['level']]}",
                    unsafe_allow_html=True)
        st.markdown(f"**Khoa gợi ý:** {DEPT_NAMES.get(r['dept'], r['dept'])} (`{r['dept']}`)")
        if r["matched"]:
            st.caption("Cụm khớp: " + ", ".join(r["matched"]))

    c1, c2, c3 = st.columns(3)
    if c1.button("Chạy triage & đẩy vào hàng đợi", type="primary"):
        rec = flow.process_intake(pid)
        if rec:
            st.success(f"Đã điều phối {pid} → {DEPT_NAMES[rec['dept']]} (mức {rec['level']})")
    if c2.button("Cân bằng tải (mức <= 3)"):
        result = flow.try_balance(flow.registry[pid])
        if result["balanced"]:
            st.success(f"Chuyển {result['from']} → {result['to']} "
                       f"(chờ {result['wait_from']} → {result['wait_to']} phút)")
        else:
            st.info(result["reason"])
    if c3.button("Xem chờ ước tính từng khoa"):
        st.dataframe(pd.DataFrame(
            {"Khoa": [DEPT_NAMES[c] for c in DEPARTMENTS],
             "Người chờ": [flow.waiting[c] for c in DEPARTMENTS],
             "Chờ ước tính (phút)": [round(flow.estimated_wait(c), 1)
                                     for c in DEPARTMENTS]}),
            use_container_width=True, hide_index=True)

    st.subheader("Hàng đợi hiện tại")
    waiting = flow.waiting_list()
    if waiting:
        st.dataframe(pd.DataFrame([
            {"Mã BN": p["id"], "Mức": p["level"], "Khoa": DEPT_NAMES[p["dept"]],
             "Giờ đến": p["arrival"], "Chờ ước tính": round(flow.estimated_wait(p["dept"]), 1)}
            for p in waiting]), use_container_width=True, hide_index=True)
    else:
        st.info("Hàng đợi trống.")


# ---------------------------------------------------------------------------
# View 3: Gọi khám
# ---------------------------------------------------------------------------

def view_call():
    st.subheader("③ Gọi bệnh nhân kế tiếp theo chính sách")
    flow = st.session_state.flow
    if st.button("Gọi bệnh nhân kế tiếp", type="primary"):
        patient = flow.call_next()
        if patient is None:
            st.warning("Hàng đợi trống.")
        else:
            st.session_state.last_called = patient
            st.session_state.monitor.add(flow.clock, patient.get("wait_est", 0))
            st.session_state.monitor_log.append((flow.clock, patient.get("wait_est", 0)))
            st.success(f"Gọi {patient['id']} → {DEPT_NAMES[patient['dept']]} "
                       f"(mức {patient['level']}, chờ ước tính {patient.get('wait_est')} phút)")
    if st.session_state.last_called:
        p = st.session_state.last_called
        st.json({k: p.get(k) for k in ("id", "level", "dept", "arrival", "wait_est", "status")})
    st.subheader("Lịch sử đã gọi")
    if flow.served:
        st.dataframe(pd.DataFrame([
            {"Mã BN": p["id"], "Mức": p["level"], "Khoa": DEPT_NAMES[p["dept"]],
             "Giờ đến": p["arrival"], "Chờ ước tính": p.get("wait_est")}
            for p in flow.served]), use_container_width=True, hide_index=True)
        if len(st.session_state.monitor_log) > 1:
            df = pd.DataFrame(st.session_state.monitor_log,
                               columns=["Thời điểm", "Thời gian chờ"])
            st.line_chart(df.set_index("Thời điểm"), height=260)
            st.caption("Deque đơn điệu: thời gian chờ lớn nhất trong cửa sổ 15 phút gần nhất "
                       f"= {st.session_state.monitor.max_wait():.1f} phút")


# ---------------------------------------------------------------------------
# View 4: Hoàn tác
# ---------------------------------------------------------------------------

def view_undo():
    st.subheader("④ Hoàn tác thao tác điều phối (Stack)")
    flow = st.session_state.flow
    st.write(f"Số thao tác có thể hoàn tác: **{len(flow.undo_stack)}**")
    if st.button("Undo một bước", type="primary"):
        rec = flow.undo()
        if rec is None:
            st.warning("Stack rỗng, không có thao tác nào để hoàn tác.")
        else:
            st.success(f"Đã hoàn tác cho {rec['id']} (về trạng thái {rec['status']})")
    st.dataframe(registry_df(), use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# View 5: Tra cứu
# ---------------------------------------------------------------------------

def view_lookup():
    st.subheader("⑤ Tra cứu bệnh nhân & so sánh giải thuật tìm kiếm")
    flow = st.session_state.flow
    pid = st.text_input("Nhập mã bệnh nhân cần tra", "BN00001")
    if st.button("Tra cứu (dict O(1) trung bình)"):
        rec = flow.lookup(pid.strip())
        if rec:
            st.json(rec)
        else:
            st.error("Không tìm thấy mã định danh.")

    st.divider()
    st.markdown("**So sánh hiệu năng tìm kiếm trên tập dữ liệu sinh tự động**")
    if st.button("Chạy đo (100 / 1.000 / 10.000 bản ghi)"):
        rows = performance.bench_search()
        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.line_chart(df.set_index("n"), height=280)
        st.caption("Tìm nhị phân đòi hỏi dữ liệu đã sắp xếp; dict tra cứu trung bình O(1); "
                   "tuần tự O(n).")


# ---------------------------------------------------------------------------
# View 6: Hóa đơn & thanh toán
# ---------------------------------------------------------------------------

def view_payment():
    st.subheader("⑥ Hóa đơn và thanh toán")
    flow, fin = st.session_state.flow, st.session_state.fin
    served_ids = [p["id"] for p in flow.served] or list(flow.registry.keys())
    pid = st.selectbox("Chọn bệnh nhân lập hóa đơn", served_ids)
    patient = flow.lookup(pid)
    if st.button("Lập hóa đơn (make_invoice)") and patient:
        inv = fin.make_invoice(patient)
        st.success(f"{inv['invoice_id']}: tổng {inv['total']:,}đ | "
                   f"BHYT {inv['bhyt_pay']:,}đ | BN trả {inv['patient_pay']:,}đ")

    if fin.invoices:
        st.dataframe(pd.DataFrame([
            {"Mã HĐ": i["invoice_id"], "Mã BN": i["patient_id"],
             "Tổng": i["total"], "BHYT trả": i["bhyt_pay"],
             "BN trả": i["patient_pay"], "Trạng thái": i["status"],
             "Mã GD": i["txn_id"] or "-"}
            for i in fin.invoices.values()]),
            use_container_width=True, hide_index=True)
        st.subheader("Thanh toán")
        inv_id = st.selectbox("Chọn hóa đơn", list(fin.invoices.keys()))
        txn = st.text_input("Mã giao dịch (duy nhất, chống trùng bằng set)", "TXN00001")
        amount = st.number_input("Số tiền bệnh nhân trả (VND)", 0, 100_000_000,
                                 int(fin.invoices[inv_id]["patient_pay"]))
        if st.button("Thanh toán", type="primary"):
            result = fin.pay(inv_id, txn.strip(), int(amount))
            msg, kind = PAY_BADGE[result]
            getattr(st, kind)(f"{result}: {msg}")
        st.caption("Trạng thái: OK | ALERT_LARGE (>= 20 triệu) | NOT_FOUND | "
                   "ALREADY_PAID | DUPLICATE_TXN | AMOUNT_MISMATCH")


# ---------------------------------------------------------------------------
# View 7: Top-k
# ---------------------------------------------------------------------------

def view_topk():
    st.subheader("⑦ Top-k hóa đơn lớn nhất (min-heap kích thước k)")
    fin = st.session_state.fin
    if not fin.invoices:
        st.info("Chưa có hóa đơn. Lập hóa đơn ở mục ⑥.")
        return
    k = st.slider("k", 1, 10, 3)
    heap_top = top_k(list(fin.invoices.values()), k)
    builtin_top = top_k_builtin(list(fin.invoices.values()), k)
    df = pd.DataFrame([{"Mã HĐ": i["invoice_id"], "BN trả": i["patient_pay"]}
                       for i in heap_top])
    st.dataframe(df, use_container_width=True, hide_index=True)
    same = [i["invoice_id"] for i in heap_top] == [i["invoice_id"] for i in builtin_top]
    st.caption(f"Kết quả khớp với sorted(): **{same}**. "
               "Heap O(n log k) thắng sorted() O(n log n) khi k nhỏ và n lớn.")


# ---------------------------------------------------------------------------
# View 8/9: CSV
# ---------------------------------------------------------------------------

def view_csv():
    st.subheader("⑧ Nhập CSV")
    kind = st.radio("Loại file", ["Bệnh nhân", "Hóa đơn"], horizontal=True)
    up = st.file_uploader("Chọn file CSV", type=["csv"])
    if up and st.button("Import", type="primary"):
        suffix = ".csv"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
            f.write(up.getvalue())
            path = f.name
        fields = PATIENT_FIELDS if kind == "Bệnh nhân" else INVOICE_FIELDS
        rows, errors = import_csv(path, fields)
        os.unlink(path)
        if errors:
            st.warning(f"{len(errors)} dòng lỗi (thiếu cột / số âm / không phải số / trùng mã):")
            for e in errors[:8]:
                st.write("- " + e)
        st.success(f"Đọc hợp lệ {len(rows)} dòng.")
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.subheader("⑨ Xuất CSV")
    col1, col2 = st.columns(2)
    with col1:
        reg_rows = list(st.session_state.flow.registry.values())
        if reg_rows:
            buf = io.StringIO()
            pd.DataFrame([{k: r.get(k) for k in PATIENT_FIELDS} for r in reg_rows]
                         ).to_csv(buf, index=False)
            st.download_button("Tải CSV bệnh nhân", buf.getvalue(),
                               "patients.csv", "text/csv")
    with col2:
        inv_rows = list(st.session_state.fin.invoices.values())
        if inv_rows:
            buf = io.StringIO()
            pd.DataFrame([{k: r.get(k) for k in INVOICE_FIELDS} for r in inv_rows]
                         ).to_csv(buf, index=False)
            st.download_button("Tải CSV hóa đơn", buf.getvalue(),
                               "invoices.csv", "text/csv")
    st.caption("Bộ import xử lý dòng thiếu cột, số tiền âm/không phải số, mã trùng; "
               "bộ export ghi qua file tạm rồi thay thế nguyên tử, không phá dữ liệu gốc.")


# ---------------------------------------------------------------------------
# View 10: Mô phỏng & đánh giá
# ---------------------------------------------------------------------------

def view_simulation():
    st.subheader("⑩ Mô phỏng sự kiện rời rạc & đánh giá 4 chính sách")
    col1, col2, col3 = st.columns(3)
    seed = col1.number_input("Seed", 0, 999, 42)
    scale = col2.selectbox("Hệ số tải", [0.8, 1.0, 1.2], format_func=lambda x: f"{x}x")
    policies = col3.multiselect("Chính sách", POLICIES, default=POLICIES,
                                format_func=lambda x: POLICY_LABELS[x])
    if st.button("Chạy mô phỏng", type="primary"):
        patients = gen_patients(seed=int(seed), rate_scale=float(scale))
        runs, summaries = {}, {}
        progress = st.progress(0.0)
        for i, policy in enumerate(policies):
            runs[policy] = simulate(patients, policy=policy, seed=int(seed))
            summaries[policy] = summarize(runs[policy])
            progress.progress((i + 1) / len(policies))
        st.session_state["sim_summaries"] = summaries
        st.session_state["sim_runs"] = runs
        df = pd.DataFrame([
            {"Chính sách": POLICY_LABELS[p], "Served": s["served"], "LWBS": s["lwbs"],
             "Chờ TB (phút)": round(s["avg_wait"], 1), "Chờ p95": round(s["p95_wait"], 1),
             "Doanh thu mất (VND)": s["lost_revenue"],
             "Doanh thu thực thu (VND)": s["collected_revenue"]}
            for p, s in summaries.items()])
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.pyplot(fig_lost_revenue(summaries))
        st.pyplot(fig_sla_violation(summaries))
        if len(runs) > 1:
            st.pyplot(fig_wait_by_level(runs))

    if "sim_summaries" in st.session_state:
        with st.expander("Mức sử dụng bác sĩ theo khoa"):
            util = pd.DataFrame({
                POLICY_LABELS[p]: [round(u * 100, 1) for u in s["utilization"].values()]
                for p, s in st.session_state["sim_summaries"].items()},
                index=list(DEPARTMENTS.keys()))
            st.dataframe(util)

    st.divider()
    st.markdown("**Thí nghiệm nhiều seed + độ nhạy tải + khoảng tin cậy 95%**")
    n_seeds = st.selectbox("Số seed lặp lại", [5, 10, 20], index=0)
    if st.button("Chạy thí nghiệm (có thể mất 30-60 giây)"):
        factory = lambda seed, rate_scale: gen_patients(seed=seed, rate_scale=rate_scale)
        exp = run_experiments(factory, seeds=int(n_seeds))
        st.dataframe(pd.DataFrame(exp["rows"]), use_container_width=True, hide_index=True)
        ci_df = pd.DataFrame([
            {"So sánh (EDF_bal trừ policy)": POLICY_LABELS[p],
             "Hiệu số chờ TB": round(v["mean_diff"], 2),
             "CI 95% dưới": round(v["ci_low"], 2), "CI 95% trên": round(v["ci_high"], 2)}
            for p, v in exp["ci95"].items()])
        st.dataframe(ci_df, use_container_width=True, hide_index=True)
        st.pyplot(fig_sensitivity(exp["rows"]))


# ---------------------------------------------------------------------------
# View: Hiệu năng thuật toán
# ---------------------------------------------------------------------------

def view_performance():
    st.subheader("⚙️ Đo hiệu năng thuật toán & cấu trúc dữ liệu")
    if st.button("Đo tìm kiếm (100 / 1.000 / 10.000)"):
        df = pd.DataFrame(performance.bench_search())
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.line_chart(df.set_index("n"), height=260)
    if st.button("Đo sắp xếp (insertion / merge / sorted)"):
        df = pd.DataFrame(performance.bench_sort(n=1500))
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.caption("Insertion tốt nhất O(n), trung bình O(n²); merge ổn định O(n log n).")
    if st.button("Đo cấu trúc: deque / heap / Trie"):
        df = pd.DataFrame(performance.bench_structures(n=3000))
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.caption("deque O(1) vs list.pop(0) O(n); heap O(log n) vs resort O(n log n)/lần; "
                   "Trie theo tiền tố vs quét toàn bộ từ điển.")


# ---------------------------------------------------------------------------
# View: Sơ đồ bệnh viện (Dijkstra)
# ---------------------------------------------------------------------------

def view_hospital():
    st.subheader("🗺️ Sơ đồ bệnh viện - thời gian đi bộ từ Sảnh (Dijkstra)")
    g = default_hospital_graph()
    dist, _ = g.dijkstra("Sanh")
    st.dataframe(pd.DataFrame(
        {"Điểm đến": [DEPT_NAMES.get(c, c) for c in dist],
         "Phút đi bộ": [round(dist[c], 1) for c in dist]}),
        use_container_width=True, hide_index=True)
    path, minutes = g.shortest_path("Sanh", "TK")
    st.success(" → ".join(path) + f"  |  {minutes:.1f} phút (đường ngắn nhất tới Thần kinh)")
    st.caption("Dijkstra dùng khi trọng số cạnh (phút đi bộ) không bằng nhau; "
               "BFS chỉ cho đường ít cạnh, không phải đường nhanh nhất.")


# ---------------------------------------------------------------------------
# Menu sidebar
# ---------------------------------------------------------------------------

PAGES = {
    "🌿 Tổng quan": view_overview,
    "① Đăng ký": view_register,
    "② Triage & điều phối": view_triage,
    "③ Gọi khám": view_call,
    "④ Hoàn tác": view_undo,
    "⑤ Tra cứu": view_lookup,
    "⑥ Hóa đơn & thanh toán": view_payment,
    "⑦ Top-k hóa đơn": view_topk,
    "⑧⑨ Nhập / Xuất CSV": view_csv,
    "⑩ Mô phỏng & đánh giá": view_simulation,
    "⚙️ Hiệu năng thuật toán": view_performance,
    "🗺️ Sơ đồ bệnh viện": view_hospital,
}

st.sidebar.title("🌿 MediFlow")
choice = st.sidebar.radio("Điều hướng", list(PAGES.keys()))
st.sidebar.caption("Thang điểm học thuật - không dùng cho lâm sàng thật.\n"
                    "Đề xuất chạy thử: ① nạp mẫu → ② triage → ③ gọi khám → "
                    "⑥ thanh toán → ⑩ mô phỏng.")
PAGES[choice]()
