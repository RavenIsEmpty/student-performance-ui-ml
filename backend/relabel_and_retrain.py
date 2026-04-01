import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import joblib

# ===== School policy =====
ATTENDANCE_GATE = 70   # Attendance Score Requirement 70 up
PASS_SCORE = 50   # Pass Score Requirement 50 Up

W_ASSIGNMENT = 0.20
W_QUIZ = 0.20 
W_EXAM = 0.60 


def relabel(attendance, assignment, quiz, exam):
    if attendance < ATTENDANCE_GATE:
        return "Fail"
    score = (W_ASSIGNMENT * assignment) + (W_QUIZ * quiz) + (W_EXAM * exam)
    return "Pass" if score >= PASS_SCORE else "Fail"


def main():
    root = Path(__file__).resolve().parents[1]  # project root
    data_path = root / "data" / "student_data.csv"
    model_path = root / "model" / "model.joblib"

    df = pd.read_csv(data_path)

    old = df["result"].astype(str).copy()

    df["result"] = df.apply(
        lambda r: relabel(
            float(r["attendance"]),
            float(r["assignment"]),
            float(r["quiz"]),
            float(r["exam"]),
        ),
        axis=1
    )

    changed = (old != df["result"].astype(str)).sum()
    print(f"✅ Relabel done. Changed labels: {changed}/{len(df)}")

    # overwrite CSV with new labels
    df.to_csv(data_path, index=False)
    print(f"✅ Saved: {data_path}")

    # Train Decision Tree
    X = df[["attendance", "assignment", "quiz", "exam"]].values
    y = (df["result"] == "Pass").astype(int).values  # Pass=1 Fail=0

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = DecisionTreeClassifier(max_depth=4, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"✅ Test accuracy: {acc:.4f}")

    payload = {
        "model": model,
        "accuracy": float(acc),
        "attendance_gate": ATTENDANCE_GATE,
        "weights": {"assignment": W_ASSIGNMENT, "quiz": W_QUIZ, "exam": W_EXAM},
        "pass_score": PASS_SCORE,
        "features": ["attendance", "assignment", "quiz", "exam"],
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, model_path)
    print(f"✅ Saved model: {model_path}")


if __name__ == "__main__":
    main()
