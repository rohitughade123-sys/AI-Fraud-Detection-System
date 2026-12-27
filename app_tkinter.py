"""
Legacy Tkinter desktop interface updated to share the PaySim v2.0
inference and validation pipeline (fraud_pipeline.py).
"""

from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, ttk

from fraud_pipeline import (
    VALID_TRANSACTION_TYPES,
    FraudModelService,
    ValidationError,
)


def main() -> None:
    try:
        service = FraudModelService.load()
    except Exception as exc:
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("Model Load Error", str(exc))
        return

    root = tk.Tk()
    root.title("AI Fraud Detection System (PaySim v2.0)")
    root.geometry("460x580")
    root.configure(bg="#0f172a")

    tk.Label(
        root,
        text="AI Fraud Detection System",
        font=("Segoe UI", 15, "bold"),
        bg="#0f172a",
        fg="#38bdf8",
    ).pack(pady=(16, 4))

    tk.Label(
        root,
        text=f"Model: {service.model_name} (threshold={service.threshold:.2f})",
        font=("Segoe UI", 9),
        bg="#0f172a",
        fg="#94a3b8",
    ).pack(pady=(0, 12))

    form = tk.Frame(root, bg="#0f172a")
    form.pack(padx=30, fill="x")

    tk.Label(form, text="Transaction Type", bg="#0f172a", fg="#e2e8f0").pack(anchor="w")
    type_var = tk.StringVar(value="TRANSFER")
    type_box = ttk.Combobox(
        form, textvariable=type_var, values=VALID_TRANSACTION_TYPES, state="readonly"
    )
    type_box.pack(fill="x", pady=(2, 10))

    field_specs = [
        ("step", "Simulation Step (hour integer, e.g. 120)", "120"),
        ("amount", "Transaction Amount", "95000"),
        ("oldbalanceOrg", "Sender Start Balance", "110000"),
        ("newbalanceOrig", "Sender End Balance", "15000"),
        ("oldbalanceDest", "Receiver Start Balance", "0"),
        ("newbalanceDest", "Receiver End Balance", "0"),
    ]
    entries = {}
    for key, label, default in field_specs:
        tk.Label(form, text=label, bg="#0f172a", fg="#e2e8f0").pack(anchor="w")
        entry = tk.Entry(form, bg="#1e293b", fg="white", insertbackground="white")
        entry.insert(0, default)
        entry.pack(fill="x", pady=(2, 10), ipady=4)
        entries[key] = entry

    def on_analyze() -> None:
        payload = {"type": type_var.get()}
        for k, entry in entries.items():
            payload[k] = entry.get().strip()
        try:
            res = service.predict_one(payload, include_explanation=True)
        except ValidationError as exc:
            messagebox.showerror("Validation Error", str(exc))
            return
        except Exception as exc:
            messagebox.showerror("Prediction Error", str(exc))
            return

        top_reasons = "\n".join(
            f"  • {c['label']}: {c['contribution']:+.4f}"
            for c in res.get("explanation", {}).get("contributions", [])[:5]
        )
        messagebox.showinfo(
            "Fraud Analysis Result",
            f"Prediction: {res['prediction_label']}\n"
            f"Risk Level: {res['risk_level']}\n"
            f"Fraud Probability: {res['fraud_probability_pct']:.2f}%\n"
            f"Anomaly Percentile: {res['anomaly_percentile']:.1f}%\n\n"
            f"Top SHAP Factors:\n{top_reasons or '  N/A'}\n\n"
            f"Action: {res['recommendation']}",
        )

    tk.Button(
        root,
        text="Analyze Transaction",
        command=on_analyze,
        bg="#0ea5e9",
        fg="white",
        activebackground="#0284c7",
        font=("Segoe UI", 11, "bold"),
        relief="flat",
        cursor="hand2",
    ).pack(pady=18, ipadx=20, ipady=8)

    root.mainloop()


if __name__ == "__main__":
    main()
