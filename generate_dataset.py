import pandas as pd
import numpy as np

np.random.seed(42)

ROWS = 2000

data = []

location_options = [
    "Home Location",
    "Different City",
    "Different State",
    "International"
]

payment_methods = [
    "UPI",
    "Debit Card",
    "Credit Card",
    "Net Banking",
    "Wallet",
    "ATM Withdrawal",
    "POS Machine"
]

frequency_options = [
    "Multiple Times Today",
    "Daily",
    "Every 2-3 Days",
    "Weekly",
    "Monthly"
]

device_options = [
    "Known Device",
    "New Device"
]


for _ in range(ROWS):

    # NORMAL CUSTOMER BEHAVIOR

    avg_amount = np.random.uniform(200, 3000)
    avg_amount += np.random.normal(0, 50)
    avg_amount = max(avg_amount, 100)

    amount = avg_amount * np.random.uniform(0.75, 1.25)
    amount += np.random.normal(0, 30)
    amount = max(amount, 50)

    location = np.random.choice(
        location_options,
        p=[0.60, 0.25, 0.10, 0.05]
    )

    payment = np.random.choice(payment_methods)

    frequency = np.random.choice(
        frequency_options,
        p=[0.10, 0.25, 0.25, 0.25, 0.15]
    )

    device = np.random.choice(
        device_options,
        p=[0.90, 0.10]
    )

    hour = np.random.randint(6, 23)

    day = np.random.randint(1, 31)

    weekend = np.random.choice(
        [0, 1],
        p=[0.70, 0.30]
    )

    time_gap_minutes = np.random.exponential(scale=300)
    time_gap_minutes = max(time_gap_minutes, 1)

    is_fraud = 0


    # FRAUD INJECTION

    if np.random.rand() < 0.20:

        is_fraud = 1

        fraud_type = np.random.choice([
            "high_amount",
            "rapid_transactions",
            "night_transaction",
            "location_anomaly",
            "new_device",
            "combined"
        ])


        if fraud_type == "high_amount":

            amount = avg_amount * np.random.uniform(2.0, 5.0)


        elif fraud_type == "rapid_transactions":

            time_gap_minutes = np.random.uniform(0.1, 5)

            frequency = np.random.choice([
                "Multiple Times Today",
                "Daily"
            ])


        elif fraud_type == "night_transaction":

            hour = np.random.randint(0, 5)


        elif fraud_type == "location_anomaly":

            location = np.random.choice([
                "Different State",
                "International"
            ])


        elif fraud_type == "new_device":

            device = "New Device"


        elif fraud_type == "combined":

            amount = avg_amount * np.random.uniform(2.0, 4.0)

            time_gap_minutes = np.random.uniform(1, 10)

            hour = np.random.randint(0, 5)

            location = np.random.choice([
                "Different State",
                "International"
            ])

            device = "New Device"


        amount += np.random.normal(0, 50)
        amount = max(amount, 50)


    # FEATURE ENGINEERING

    deviation = abs(
        amount - avg_amount
    )

    amount_ratio = (
        amount / (avg_amount + 1)
    )


    data.append([

        amount,
        location,
        payment,
        frequency,
        avg_amount,
        time_gap_minutes,
        deviation,
        hour,
        day,
        weekend,
        device,
        amount_ratio,
        is_fraud

    ])


# CREATE DATAFRAME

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
    "Amount_Ratio",
    "Is_Fraudulent"

]

df = pd.DataFrame(
    data,
    columns=columns
)


# SAVE

df.to_csv(
    "fraud_dataset.csv",
    index=False
)


# OUTPUT

print("======================================")
print("✅ NEW FRAUD DATASET GENERATED")
print("======================================")

print(
    f"Total transactions : {len(df)}"
)

print(
    f"Fraud transactions : {df['Is_Fraudulent'].sum()}"
)

print(
    f"Fraud percentage   : "
    f"{df['Is_Fraudulent'].mean() * 100:.2f}%"
)

print("\nColumns:")

for column in df.columns:
    print(" -", column)

print("\nLocation distribution:")
print(
    df["Location"].value_counts()
)

print("\nPayment method distribution:")
print(
    df["Payment_Method"].value_counts()
)

print("\nFrequency distribution:")
print(
    df["Transaction_Frequency"].value_counts()
)

print("\nDevice distribution:")
print(
    df["Device_Status"].value_counts()
)

print("\n======================================")
print("Dataset saved as fraud_dataset.csv")
print("======================================")