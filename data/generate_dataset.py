"""
generate_dataset.py
====================
Generates a realistic, intentionally messy telecom churn dataset.
Real-world data is NEVER clean — this simulates that.

Intentional issues added (for data cleaning practice):
  - Missing values in TotalCharges, tenure, MonthlyCharges
  - Inconsistent casing (male/Male/MALE)
  - Whitespace in string columns
  - Duplicate rows (small %)
  - Outlier values in MonthlyCharges
  - Mixed types in SeniorCitizen column

Run:
    python generate_dataset.py
Output:
    telco_churn_raw.csv  ← messy (for cleaning practice)
    telco_churn_real_sample.csv ← note about Kaggle dataset
"""

import pandas as pd
import numpy as np
import os

np.random.seed(42)
N = 7043


def generate_base_data(n):
    """Generate core customer fields."""
    customer_id = ["CUST_" + str(i).zfill(5) for i in range(1, n + 1)]
    gender = np.random.choice(["Male", "Female"], n)
    senior_citizen = np.random.choice([0, 1], n, p=[0.84, 0.16])
    partner = np.random.choice(["Yes", "No"], n)
    dependents = np.random.choice(["Yes", "No"], n, p=[0.30, 0.70])
    tenure = np.random.randint(1, 73, n).astype(float)
    return customer_id, gender, senior_citizen, partner, dependents, tenure


def generate_service_data(n, tenure):
    """Generate service subscription fields."""
    phone_service = np.random.choice(["Yes", "No"], n, p=[0.90, 0.10])
    multiple_lines = np.where(
        phone_service == "No", "No phone service",
        np.random.choice(["Yes", "No"], n)
    )
    internet_service = np.random.choice(
        ["DSL", "Fiber optic", "No"], n, p=[0.34, 0.44, 0.22]
    )
    no_inet = internet_service == "No"
    online_security   = np.where(no_inet, "No internet service", np.random.choice(["Yes", "No"], n))
    online_backup     = np.where(no_inet, "No internet service", np.random.choice(["Yes", "No"], n))
    device_protection = np.where(no_inet, "No internet service", np.random.choice(["Yes", "No"], n))
    tech_support      = np.where(no_inet, "No internet service", np.random.choice(["Yes", "No"], n))
    streaming_tv      = np.where(no_inet, "No internet service", np.random.choice(["Yes", "No"], n))
    streaming_movies  = np.where(no_inet, "No internet service", np.random.choice(["Yes", "No"], n))
    return (phone_service, multiple_lines, internet_service,
            online_security, online_backup, device_protection,
            tech_support, streaming_tv, streaming_movies)


def generate_billing_data(n, internet_service):
    """Generate billing and contract fields."""
    contract = np.random.choice(
        ["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.21, 0.24]
    )
    paperless_billing = np.random.choice(["Yes", "No"], n, p=[0.59, 0.41])
    payment_method = np.random.choice([
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)"
    ], n, p=[0.34, 0.23, 0.22, 0.21])

    monthly_charges = np.where(
        internet_service == "Fiber optic", np.random.uniform(70, 110, n),
        np.where(internet_service == "DSL", np.random.uniform(40, 80, n),
                 np.random.uniform(18, 35, n))
    )
    monthly_charges = np.round(monthly_charges, 2)
    return contract, paperless_billing, payment_method, monthly_charges


def generate_churn(n, contract, tenure, internet_service, monthly_charges, payment_method):
    """Compute realistic churn probability per customer."""
    prob = np.zeros(n)
    prob += np.where(contract == "Month-to-month", 0.20, 0)
    prob += np.where(contract == "One year",       0.05, 0)
    prob += np.where(contract == "Two year",       0.02, 0)
    prob += np.where(tenure < 12,  0.10, 0)
    prob += np.where(tenure > 48, -0.05, 0)
    prob += np.where(internet_service == "Fiber optic", 0.08, 0)
    prob += np.where(monthly_charges > 80, 0.07, 0)
    prob += np.where(payment_method == "Electronic check", 0.05, 0)
    prob = np.clip(prob, 0.05, 0.75)
    return np.where(np.random.binomial(1, prob), "Yes", "No")


def inject_real_world_mess(df, n):
    """
    Intentionally inject data quality issues that mimic real-world datasets.
    This makes data cleaning non-trivial and impressive to show in interviews.
    """
    rng = np.random.default_rng(99)

    # 1. Missing values — TotalCharges (11 rows), tenure (5 rows), MonthlyCharges (3 rows)
    df.loc[rng.choice(n, 11, replace=False), "TotalCharges"] = np.nan
    df.loc[rng.choice(n, 5,  replace=False), "tenure"]        = np.nan
    df.loc[rng.choice(n, 3,  replace=False), "MonthlyCharges"] = np.nan

    # 2. Inconsistent casing in gender
    mask = rng.choice(n, 80, replace=False)
    df.loc[mask[:40], "gender"] = df.loc[mask[:40], "gender"].str.lower()
    df.loc[mask[40:], "gender"] = df.loc[mask[40:], "gender"].str.upper()

    # 3. Extra whitespace in Contract column
    ws_mask = rng.choice(n, 50, replace=False)
    df.loc[ws_mask, "Contract"] = " " + df.loc[ws_mask, "Contract"] + " "

    # 4. Duplicate rows (~0.5%)
    dup_idx = rng.choice(n, 35, replace=False)
    df = pd.concat([df, df.iloc[dup_idx]], ignore_index=True)

    # 5. Outliers in MonthlyCharges (a few extreme values)
    outlier_idx = rng.choice(n, 4, replace=False)
    df.loc[outlier_idx, "MonthlyCharges"] = [350.0, 0.01, 999.99, -5.0]

    # 6. SeniorCitizen mixed types — store column as object, inject string "0"/"1" for some rows
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(object)
    str_mask = rng.choice(n, 100, replace=False)
    df.loc[str_mask, "SeniorCitizen"] = df.loc[str_mask, "SeniorCitizen"].apply(str)

    return df


def main():
    print("=" * 55)
    print("  TELECOM CHURN DATASET GENERATOR")
    print("  Simulates real-world messy data")
    print("=" * 55)

    n = N
    customer_id, gender, senior_citizen, partner, dependents, tenure = generate_base_data(n)
    (phone_service, multiple_lines, internet_service,
     online_security, online_backup, device_protection,
     tech_support, streaming_tv, streaming_movies) = generate_service_data(n, tenure)
    contract, paperless_billing, payment_method, monthly_charges = generate_billing_data(n, internet_service)

    total_charges = np.round(monthly_charges * tenure + np.random.uniform(-5, 5, n), 2)
    churn = generate_churn(n, contract, tenure, internet_service, monthly_charges, payment_method)

    df = pd.DataFrame({
        "customerID":        customer_id,
        "gender":            gender,
        "SeniorCitizen":     senior_citizen,
        "Partner":           partner,
        "Dependents":        dependents,
        "tenure":            tenure,
        "PhoneService":      phone_service,
        "MultipleLines":     multiple_lines,
        "InternetService":   internet_service,
        "OnlineSecurity":    online_security,
        "OnlineBackup":      online_backup,
        "DeviceProtection":  device_protection,
        "TechSupport":       tech_support,
        "StreamingTV":       streaming_tv,
        "StreamingMovies":   streaming_movies,
        "Contract":          contract,
        "PaperlessBilling":  paperless_billing,
        "PaymentMethod":     payment_method,
        "MonthlyCharges":    monthly_charges,
        "TotalCharges":      total_charges,
        "Churn":             churn,
    })

    df = inject_real_world_mess(df, n)

    out_path = os.path.join(os.path.dirname(__file__), "telco_churn_raw.csv")
    df.to_csv(out_path, index=False)

    print(f"\n✅ Raw (messy) dataset saved → telco_churn_raw.csv")
    print(f"   Total rows (with duplicates): {len(df):,}")
    print(f"   Columns: {df.shape[1]}")
    print(f"\n📌 Data quality issues injected:")
    print(f"   Missing TotalCharges  : {df['TotalCharges'].isna().sum()}")
    print(f"   Missing tenure        : {df['tenure'].isna().sum()}")
    print(f"   Missing MonthlyCharges: {df['MonthlyCharges'].isna().sum()}")
    print(f"   Duplicate rows        : ~35")
    print(f"   Inconsistent casing   : gender column")
    print(f"   Whitespace issues     : Contract column")
    print(f"   Outlier charges       : 4 extreme values")
    print(f"\n💡 Next step: Run python/churn_analysis.py")
    print("=" * 55)


if __name__ == "__main__":
    main()
