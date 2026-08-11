from flask import Flask, render_template, request
import numpy as np
import pandas as pd
import joblib
import traceback

app = Flask(__name__)


# ============================================================
# LOAD TRAINED MODELS
# ============================================================

rf = joblib.load("rf_model.pkl")
gb = joblib.load("gb_model.pkl")
xgb = joblib.load("xgb_model.pkl")
iso = joblib.load("iso_model.pkl")
preprocessor = joblib.load("preprocessor.pkl")


# ============================================================
# FEATURE COLUMNS
# ============================================================

columns = [
    "Transaction_Amount",
    "Location",
    "Payment_Method",
    "Transaction_Frequency",
    "Average_Transaction_Amount",
    "Time_Since_Last_Transaction",
    "Deviation_From_Avg",
    "Hour",
    "Day",
    "Weekend",
    "Device_Status",
    "Amount_Ratio"
]


# ============================================================
# CONVERT TIME TO MINUTES
# ============================================================

def convert_to_minutes(value, unit):

    value = float(value)

    if unit == "seconds":
        return value / 60

    elif unit == "minutes":
        return value

    elif unit == "hours":
        return value * 60

    elif unit == "days":
        return value * 1440

    elif unit == "months":
        return value * 43200

    else:
        return value


# ============================================================
# HOME PAGE
# ============================================================

@app.route("/")
def home():
    return render_template("index.html")


# ============================================================
# PREDICTION
# ============================================================

@app.route("/predict", methods=["POST"])
def predict():

    try:

        # ----------------------------------------------------
        # GET INPUTS FROM FORM
        # ----------------------------------------------------

        amount = float(request.form["amount"])

        location = request.form["location"]

        payment_method = request.form["payment_method"]

        frequency = request.form["frequency"]

        avg_amount = float(request.form["avg"])

        time_value = float(request.form["time_value"])

        time_unit = request.form["time_unit"]

        hour = int(request.form["hour"])

        day = int(request.form["day"])

        weekend = int(request.form["weekend"])

        device = request.form["device"]


        # ----------------------------------------------------
        # TIME CONVERSION
        # ----------------------------------------------------

        time_gap = convert_to_minutes(
            time_value,
            time_unit
        )


        # ----------------------------------------------------
        # DERIVED FEATURES
        # ----------------------------------------------------

        deviation = abs(
            amount - avg_amount
        )

        amount_ratio = (
            amount / (avg_amount + 1)
        )


        # ----------------------------------------------------
        # CREATE INPUT DATAFRAME
        # ----------------------------------------------------

        sample = pd.DataFrame([{

            "Transaction_Amount": amount,

            "Location": location,

            "Payment_Method": payment_method,

            "Transaction_Frequency": frequency,

            "Average_Transaction_Amount": avg_amount,

            "Time_Since_Last_Transaction": time_gap,

            "Deviation_From_Avg": deviation,

            "Hour": hour,

            "Day": day,

            "Weekend": weekend,

            "Device_Status": device,

            "Amount_Ratio": amount_ratio

        }])


        # ----------------------------------------------------
        # PREPROCESS INPUT
        # ----------------------------------------------------

        sample_processed = preprocessor.transform(sample)


        # ----------------------------------------------------
        # ISOLATION FOREST
        # ----------------------------------------------------

        anomaly = -iso.decision_function(
            sample_processed
        )

        sample_final = np.column_stack(
            (
                sample_processed,
                anomaly
            )
        )


        # ----------------------------------------------------
        # INDIVIDUAL MODEL PROBABILITIES
        # ----------------------------------------------------

        rf_probability = rf.predict_proba(
            sample_final
        )[0][1]

        gb_probability = gb.predict_proba(
            sample_final
        )[0][1]

        xgb_probability = xgb.predict_proba(
            sample_final
        )[0][1]


        # ----------------------------------------------------
        # WEIGHTED ENSEMBLE
        # ----------------------------------------------------

        ensemble_probability = (

            0.40 * rf_probability
            + 0.30 * gb_probability
            + 0.30 * xgb_probability

        )


        # ----------------------------------------------------
        # FRAUD SCORE
        # ----------------------------------------------------

        fraud_score = (
            ensemble_probability
            + anomaly[0]
        )


        # Additional risk signals
        if amount_ratio > 2:
            fraud_score += 0.15

        if time_gap < 10:
            fraud_score += 0.10

        if hour < 5:
            fraud_score += 0.15

        if device == "New Device":
            fraud_score += 0.10

        if location in [
            "Different State",
            "International"
        ]:
            fraud_score += 0.10


        # Keep between 0 and 1
        fraud_score = max(
            0,
            min(
                fraud_score,
                1
            )
        )


        # ----------------------------------------------------
        # RISK CLASSIFICATION
        # ----------------------------------------------------

        if fraud_score >= 0.85:

            result = "FRAUD DETECTED"

            risk_level = "HIGH RISK"

            risk_class = "high"

            recommendation = (
                "Hold or block the transaction "
                "and perform manual verification."
            )


        elif fraud_score >= 0.60:

            result = "SUSPICIOUS TRANSACTION"

            risk_level = "MEDIUM RISK"

            risk_class = "medium"

            recommendation = (
                "Manual verification is recommended "
                "before approving the transaction."
            )


        else:

            result = "NORMAL TRANSACTION"

            risk_level = "LOW RISK"

            risk_class = "low"

            recommendation = (
                "Transaction appears low risk "
                "and can be approved."
            )


        # ----------------------------------------------------
        # MODEL VOTES
        # ----------------------------------------------------

        rf_vote = (
            "Fraud"
            if rf_probability >= 0.50
            else "Normal"
        )

        gb_vote = (
            "Fraud"
            if gb_probability >= 0.50
            else "Normal"
        )

        xgb_vote = (
            "Fraud"
            if xgb_probability >= 0.50
            else "Normal"
        )


        # ----------------------------------------------------
        # DYNAMIC REASONING
        # ----------------------------------------------------

        reasons = []


        # Amount
        if amount_ratio >= 2:

            reasons.append(
                "Transaction amount is significantly "
                "higher than the customer's average."
            )

        elif amount_ratio >= 1.3:

            reasons.append(
                "Transaction amount is moderately "
                "higher than the customer's average."
            )

        else:

            reasons.append(
                "Transaction amount is within a "
                "relatively normal range."
            )


        # Location
        if location == "Home Location":

            reasons.append(
                "Transaction originated from the "
                "registered/home location."
            )

        elif location == "Different City":

            reasons.append(
                "Transaction originated from a "
                "different city."
            )

        elif location == "Different State":

            reasons.append(
                "Transaction originated from a "
                "different state."
            )

        elif location == "International":

            reasons.append(
                "Transaction originated internationally."
            )


        # Device
        if device == "New Device":

            reasons.append(
                "Transaction was initiated from a "
                "new or previously unseen device."
            )

        else:

            reasons.append(
                "Transaction was initiated from a "
                "known device."
            )


        # Time gap
        if time_gap < 10:

            reasons.append(
                "Very little time has passed since "
                "the previous transaction."
            )

        elif time_gap > 1440:

            reasons.append(
                "A relatively long time has passed "
                "since the previous transaction."
            )


        # Hour
        if hour < 5:

            reasons.append(
                "Transaction occurred during "
                "unusual late-night hours."
            )

        elif 6 <= hour <= 22:

            reasons.append(
                "Transaction occurred during "
                "normal active hours."
            )


        # Model agreement
        fraud_votes = sum([
            rf_vote == "Fraud",
            gb_vote == "Fraud",
            xgb_vote == "Fraud"
        ])


        if fraud_votes == 3:

            reasons.append(
                "All three ensemble models indicate "
                "elevated fraud probability."
            )

        elif fraud_votes == 2:

            reasons.append(
                "Two of the three ensemble models "
                "indicate elevated fraud probability."
            )

        else:

            reasons.append(
                "The ensemble models show limited "
                "agreement on fraud."
            )


        # Isolation Forest
        if anomaly[0] > 0.05:

            reasons.append(
                "Isolation Forest detected an "
                "unusual transaction pattern."
            )


        # ----------------------------------------------------
        # DISPLAY VALUES
        # ----------------------------------------------------

        fraud_score_percent = round(
            fraud_score * 100,
            2
        )

        confidence_percent = round(
            ensemble_probability * 100,
            2
        )

        rf_percent = round(
            rf_probability * 100,
            2
        )

        gb_percent = round(
            gb_probability * 100,
            2
        )

        xgb_percent = round(
            xgb_probability * 100,
            2
        )


        # ----------------------------------------------------
        # SEND DATA TO RESULT PAGE
        # ----------------------------------------------------

        return render_template(

            "result.html",

            result=result,

            risk_level=risk_level,

            risk_class=risk_class,

            recommendation=recommendation,

            fraud_score=fraud_score_percent,

            confidence=confidence_percent,

            rf=rf_percent,

            gb=gb_percent,

            xgb=xgb_percent,

            rf_vote=rf_vote,

            gb_vote=gb_vote,

            xgb_vote=xgb_vote,

            reasons=reasons

        )


    # ========================================================
    # ERROR HANDLING
    # ========================================================

    except Exception as e:

        print("\n======================================")
        print("ERROR DURING PREDICTION")
        print("======================================")

        traceback.print_exc()

        print("======================================\n")

        return f"""
        <html>
        <body style="
            background:#0f172a;
            color:white;
            font-family:Arial;
            padding:40px;
        ">

            <h2 style="color:#ef4444;">
                Prediction Error
            </h2>

            <p>
                {e}
            </p>

            <br>

            <a
                href="/"
                style="
                    color:#38bdf8;
                    text-decoration:none;
                "
            >
                ← Go Back
            </a>

        </body>
        </html>
        """


# ============================================================
# RUN APPLICATION
# ============================================================

if __name__ == "__main__":

    app.run(
        debug=True
    )