import pandas as pd
from sklearn.preprocessing import StandardScaler
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "loan.csv"

def load_and_preprocess():
    df = pd.read_csv(DATA_PATH)

    # Select ONLY features used in UI
    df = df[[
        "ApplicantIncome",
        "LoanAmount",
        "Credit_History",
        "Self_Employed",
        "Property_Area",
        "Loan_Status"
    ]]

    # Handle missing values
    df["LoanAmount"].fillna(df["LoanAmount"].median(), inplace=True)
    df["Credit_History"].fillna(df["Credit_History"].mode()[0], inplace=True)
    df["Self_Employed"].fillna("No", inplace=True)

    # Encode
    df.replace({
        "Self_Employed": {"Yes": 1, "No": 0},
        "Property_Area": {"Urban": 2, "Semiurban": 1, "Rural": 0},
        "Loan_Status": {"Y": 1, "N": 0}
    }, inplace=True)

    X = df.drop("Loan_Status", axis=1)
    y = df["Loan_Status"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y, scaler
