import joblib
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from preprocess import load_and_preprocess
from pathlib import Path

# Load data
X, y, scaler = load_and_preprocess()

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# Models
models = {
    "svm_linear": SVC(kernel="linear", probability=True),
    "svm_poly": SVC(kernel="poly", degree=3, probability=True),
    "svm_rbf": SVC(kernel="rbf", gamma="scale", probability=True)
}

# Save path
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

# Train & save
for name, model in models.items():
    model.fit(X_train, y_train)
    joblib.dump(model, MODEL_DIR / f"{name}.pkl")

joblib.dump(scaler, MODEL_DIR / "scaler.pkl")

print("✅ Models trained and saved successfully")
