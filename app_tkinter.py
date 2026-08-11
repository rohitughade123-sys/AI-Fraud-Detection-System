import tkinter as tk
from tkinter import messagebox
import numpy as np
import pandas as pd
import joblib

# Load models
rf = joblib.load("rf_model.pkl")
gb = joblib.load("gb_model.pkl")
xgb = joblib.load("xgb_model.pkl")
scaler = joblib.load("scaler.pkl")
iso = joblib.load("iso_model.pkl")

# Feature names
columns = [
    "Transaction_Amount","Location","Transaction_Type","Transaction_Frequency",
    "Average_Transaction_Amount","Time_Since_Last_Transaction",
    "Deviation_From_Avg","Hour","Day","Weekend","Amount_Ratio"
]

def predict():
    try:
        amount = float(entry_amount.get())
        location = int(entry_location.get())
        type_ = int(entry_type.get())
        freq = int(entry_freq.get())
        avg = float(entry_avg.get())
        time_gap = float(entry_time.get())
        hour = int(entry_hour.get())
        day = int(entry_day.get())
        weekend = int(entry_weekend.get())

        deviation = abs(amount - avg)
        ratio = amount / (avg + 1)

        sample = pd.DataFrame([[
            amount, location, type_, freq, avg,
            time_gap, deviation, hour, day, weekend, ratio
        ]], columns=columns)

        sample_scaled = scaler.transform(sample)
        anomaly = -iso.decision_function(sample_scaled)

        sample_final = np.column_stack((sample_scaled, anomaly))

        # Ensemble
        rf_p = rf.predict_proba(sample_final)[0][1]
        gb_p = gb.predict_proba(sample_final)[0][1]
        xgb_p = xgb.predict_proba(sample_final)[0][1]

        prob = (0.4*rf_p + 0.3*gb_p + 0.3*xgb_p)

        fraud_score = prob + anomaly[0]

        if ratio > 2: fraud_score += 0.3
        if time_gap < 10: fraud_score += 0.15
        if hour < 5: fraud_score += 0.2

        fraud_score = min(fraud_score, 1)

        if fraud_score > 0.85:
            result = "⚠ FRAUD DETECTED"
        elif fraud_score > 0.6:
            result = "⚠ SUSPICIOUS"
        else:
            result = "✓ NORMAL"

        bar = "█" * int(fraud_score * 20)

        messagebox.showinfo(
            "FINAL FRAUD SYSTEM",
            f"{result}\n\n"
            f"Fraud Score: {fraud_score:.2f}\n"
            f"{bar}\n\n"
            f"Confidence: {prob:.2f}\n\n"
            f"RF: {rf_p:.2f} | GB: {gb_p:.2f} | XGB: {xgb_p:.2f}"
        )

    except:
        messagebox.showerror("Error", "Invalid Input")

# UI
root = tk.Tk()
root.title("FINAL FRAUD SYSTEM")
root.geometry("450x650")
root.configure(bg="#111")

tk.Label(root, text="💳 FINAL FRAUD SYSTEM",
         font=("Arial", 14, "bold"),
         bg="#111", fg="white").pack(pady=10)

labels = [
    "Amount","Location","Type (0/1)","Frequency",
    "Avg Amount","Time Gap","Hour","Day","Weekend"
]

entries = []

for text in labels:
    tk.Label(root, text=text, bg="#111", fg="white").pack()
    entry = tk.Entry(root, bg="#333", fg="white", insertbackground="white")
    entry.pack(pady=3)
    entries.append(entry)

(
    entry_amount, entry_location, entry_type,
    entry_freq, entry_avg, entry_time,
    entry_hour, entry_day, entry_weekend
) = entries

tk.Button(root,
          text="Analyze",
          command=predict,
          bg="#00c853",
          fg="black",
          font=("Arial", 12, "bold")).pack(pady=20)

root.mainloop()