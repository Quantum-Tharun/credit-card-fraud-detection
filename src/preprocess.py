from pathlib import Path
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

DATA_PATH = Path("data/creditcard.csv")
SCALER_PATH = Path("artifacts/scaler.joblib")
SCALE_COLS = ["Time", "Amount"]


def load_and_split_data(
    data_path: Path = DATA_PATH,
    scaler_path: Path = SCALER_PATH,
    test_size: float = 0.2,
    random_state: int = 42,
):
    df = pd.read_csv(data_path)
    df = df.drop_duplicates().reset_index(drop=True)

    X = df.drop(columns=["Class"])
    y = df["Class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    X_train = X_train.copy()
    X_test = X_test.copy()

    scaler = RobustScaler()
    X_train[SCALE_COLS] = scaler.fit_transform(X_train[SCALE_COLS])
    X_test[SCALE_COLS] = scaler.transform(X_test[SCALE_COLS])

    scaler_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, scaler_path)

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_and_split_data()
    print(f"X_train: {X_train.shape} | Fraud cases: {y_train.sum()} ({y_train.mean()*100:.4f}%)")
    print(f"X_test:  {X_test.shape}  | Fraud cases: {y_test.sum()} ({y_test.mean()*100:.4f}%)")
    print(f"Scaler saved to: {SCALER_PATH}")