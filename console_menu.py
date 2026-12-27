"""Menu console (bản chạy nhanh trên terminal / Google Colab) theo gợi ý Người 4.

1 đăng ký | 2 triage & điều phối | 3 gọi khám | 4 hoàn tác | 5 tra cứu
6 hóa đơn & thanh toán | 7 Top-k | 8 nhập CSV | 9 xuất CSV | 10 chạy mô phỏng | 0 thoát

Chạy: python console_menu.py
Giao diện đầy đủ hơn: streamlit run app.py
"""

from __future__ import annotations

import os

from mediflow.data import sample_patients, gen_patients, DEPARTMENTS, DEPT_NAMES
from mediflow.triage import MediFlow, triage
from mediflow.finance import (Finance, top_k, export_csv, import_csv,
                              PATIENT_FIELDS, INVOICE_FIELDS)
from mediflow.simulation import simulate, summarize, POLICIES, POLICY_LABELS


def pause():
    input("\nNhấn Enter để tiếp tục...")


def main():
    flow = MediFlow(policy="EDF")
    fin = Finance()
    print("=" * 64)
    print("🌿 MediFlow - Menu điều phối (console)")
    print("Thang điểm học thuật, không dùng cho người bệnh thật.")
    print("=" * 64)

    while True:
        print("\n" + "-" * 50)
        print("1. Đăng ký bệnh nhân        2. Triage & điều phối")
        print("3. Gọi khám                 4. Hoàn tác (undo)")
        print("5. Tra cứu bệnh nhân        6. Hóa đơn & thanh toán")
        print("7. Top-k hóa đơn            8. Nhập CSV")
        print("9. Xuất CSV                 10. Chạy mô phỏng")
        print("m. Nạp 15 bệnh nhân mẫu     0. Thoát")
        choice = input("Chọn mục: ").strip()

        if choice == "0":
            print("Tạm biệt.")
            break

        elif choice == "m":
            for p in sample_patients():
                print(f"  {p['id']}: {flow.register(p)}")

        elif choice == "1":
            pid = input("Mã BN (BN00001): ").strip()
            age = int(input("Tuổi: ") or 40)
            symptoms = [s.strip() for s in input("Triệu chứng (phẩy): ").split(",") if s.strip()]
            profile = {"id": pid, "age": age, "symptoms": symptoms,
                       "pain": int(input("Mức đau 0-10: ") or 0),
                       "bhyt": float(input("BHYT (0/0.8/1): ") or 0.8),
                       "vitals": {"rr": 16, "spo2": 98, "sbp": 120, "pulse": 76,
                                  "consciousness": "alert", "temp": 36.6}}
            print("Trạng thái:", flow.register(profile))

        elif choice == "2":
            pid = input("Mã BN cần triage: ").strip()
            rec = flow.process_intake(pid)
            if rec:
                r = rec["triage"]
                print(f"NEWS2={r['news2']} tổng={r['total']} mức={r['level']} "
                      f"khoa={r['dept']} ({DEPT_NAMES.get(r['dept'])})")
            else:
                print("Không tìm thấy hồ sơ.")

        elif choice == "3":
            p = flow.call_next()
            print(f"Gọi: {p['id']} -> {p['dept']}" if p else "Hàng đợi trống.")

        elif choice == "4":
            p = flow.undo()
            print("Đã hoàn tác:", p["id"] if p else "stack rỗng")

        elif choice == "5":
            pid = input("Mã BN: ").strip()
            p = flow.lookup(pid)
            print(p if p else "Không tìm thấy.")

        elif choice == "6":
            pid = input("Mã BN lập hóa đơn: ").strip()
            p = flow.lookup(pid)
            if p:
                inv = fin.make_invoice(p)
                print(f"{inv['invoice_id']} tổng={inv['total']:,} BHYT={inv['bhyt_pay']:,} "
                      f"BN trả={inv['patient_pay']:,}")
                txn = input("Mã giao dịch: ").strip()
                amt = int(input(f"Số tiền trả (={inv['patient_pay']}): ") or inv["patient_pay"])
                print("Kết quả:", fin.pay(inv["invoice_id"], txn, amt))

        elif choice == "7":
            k = int(input("k = ") or 3)
            for i, inv in enumerate(top_k(list(fin.invoices.values()), k), 1):
                print(i, inv["invoice_id"], f"{inv['patient_pay']:,}")

        elif choice == "8":
            path = input("Đường dẫn CSV bệnh nhân: ").strip()
            rows, errors = import_csv(path, PATIENT_FIELDS)
            print(f"Hợp lệ: {len(rows)} dòng; lỗi: {len(errors)}")
            for e in errors[:5]:
                print(" -", e)

        elif choice == "9":
            path = input("Đường dẫn xuất (patients.csv): ").strip() or "patients.csv"
            export_csv(path, list(flow.registry.values()), PATIENT_FIELDS)
            print("Đã xuất:", os.path.abspath(path))

        elif choice == "10":
            policy = input("Chính sách (FIFO/static/EDF/EDF_bal) [EDF]: ").strip() or "EDF"
            patients = gen_patients(seed=42, rate_scale=1.0)
            run = simulate(patients, policy=policy, seed=1)
            s = summarize(run)
            print(f"Chính sách {POLICY_LABELS.get(policy, policy)}:")
            print(f"  phục vụ={s['served']} LWBS={s['lwbs']} chờTB={s['avg_wait']:.1f} phút "
                  f"p95={s['p95_wait']:.1f} mất={s['lost_revenue']:,}đ thực={s['collected_revenue']:,.0f}đ")

        else:
            print("Mục không hợp lệ.")
        pause()


if __name__ == "__main__":
    main()
