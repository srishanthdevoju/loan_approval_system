import joblib
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
from preprocess import load_and_preprocess
from sklearn.model_selection import train_test_split

X, y, _ = load_and_preprocess("/data/loan.csv")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

models = {
    "Linear": joblib.load("../models/svm_linear.pkl"),
    "Polynomial": joblib.load("../models/svm_poly.pkl"),
    "RBF": joblib.load("../models/svm_rbf.pkl")
}

for name, model in models.items():
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    print("\n", "="*30)
    print(name)
    print("Accuracy :", acc)
    print("Precision:", prec)
    print("Recall   :", rec)
    print("Eligible Rejected (FN):", fn)
    print("Risky Approved (FP):", fp)
