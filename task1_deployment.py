import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Keep the dataset and saved model in the same folder as this script.
FOLDER = Path(__file__).resolve().parent
DATA_FILE = FOLDER / "bank.csv"
MODEL_FILE = FOLDER / "logistic_model.joblib"


def train_model():
    """Check the data, train the pipeline, and save it to disk."""
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"bank.csv was not found. Place it beside this script: {FOLDER}"
        )

    # Read the same UCI Bank Marketing dataset used in Lab 10.
    df = pd.read_csv(DATA_FILE, sep=";")
    columns = ["age", "balance", "y"]
    print("Dataset rows:", len(df))

    # LLM suggestion: count missing values and zero balances.
    print("Missing values:\n", df[columns].isna().sum())
    print("Zero balances:", (df["balance"] == 0).sum())

    # Independently verify the two checks using alternative expressions.
    print("Missing balance (check):", len(df) - df["balance"].count())
    print("Zero balances (check):", len(df[df["balance"] == 0]))

    # A zero balance can be genuine, so retain zero-balance records.
    # Remove only rows missing one of the required columns.
    df = df.dropna(subset=columns)
    print("Rows after cleaning:", len(df))

    # Convert the target labels into numeric classes: no=0, yes=1.
    X = df[["age", "balance"]]
    y = df["y"].map({"no": 0, "yes": 1})

    # Split into 80% training and 20% testing data.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # Save scaling and logistic regression together in one pipeline.
    model = Pipeline([
        ("scale", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000))
    ])
    model.fit(X_train, y_train)

    print("Training:", len(X_train), "Testing:", len(X_test))
    print("Test accuracy:", round(model.score(X_test, y_test), 3))

    # Save the complete fitted pipeline, not just the classifier.
    joblib.dump(model, MODEL_FILE)
    print("Model saved:", MODEL_FILE.name)


def show_app():
    """Load the saved model and show the interactive Streamlit interface."""
    import streamlit as st

    st.title("Bank Subscription Predictor")
    st.write("Enter the customer's age and account balance.")

    # Train automatically only if the saved model is not present.
    if not MODEL_FILE.exists():
        if not DATA_FILE.exists():
            st.error("Place bank.csv beside task1_deployment.py, then rerun.")
            st.stop()
        with st.spinner("Training and saving the model..."):
            train_model()

    # Load the pipeline saved during training.
    model = joblib.load(MODEL_FILE)

    age = st.number_input("Age", min_value=18, max_value=100, value=35)
    balance = st.number_input("Balance (EUR)", value=1000, step=100)

    if st.button("Predict"):
        # Keep the same input column names and order used during training.
        customer = pd.DataFrame({"age": [age], "balance": [balance]})
        prediction = model.predict(customer)[0]
        probability = model.predict_proba(customer)[0][1]

        st.write("Prediction:", "Yes" if prediction == 1 else "No")
        st.write(f"Probability of subscription (Yes): {probability:.2%}")


if __name__ == "__main__":
    if "--train" in sys.argv:
        train_model()
    else:
        show_app()
