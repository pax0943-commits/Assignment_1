import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt

st.title("Naive Bayes Interactive Learning System")

# =========================
# Upload Dataset
# =========================
st.header("1. Upload Dataset")
file = st.file_uploader("Upload CSV", type=["csv"])

if file:
    df = pd.read_csv(file)

    # Drop ID column if present
    if "Id" in df.columns:
        df = df.drop("Id", axis=1)

    # =========================
    # 🔥 PREPROCESSING FIX
    # =========================
    df.fillna(df.mean(numeric_only=True), inplace=True)
    df = pd.get_dummies(df)
    df = df.apply(pd.to_numeric)

    # Debug (optional)
    st.write("Data Types:", df.dtypes)

    # =========================
    # Dataset Preview
    # =========================
    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    st.write("Shape:", df.shape)
    st.write("Columns:", df.columns.tolist())

    # =========================
    # EDA
    # =========================
    st.header("2. Exploratory Data Analysis")

    st.write("Statistical Summary")
    st.write(df.describe())

    col = st.selectbox("Select column for histogram", df.columns)
    fig, ax = plt.subplots()
    sns.histplot(df[col], ax=ax)
    st.pyplot(fig)

    # =========================
    # Train Model (FIXED MEMORY)
    # =========================
    st.header("3. Train Naive Bayes Model")

    target = st.selectbox("Select Target Column", df.columns)

    if "model" not in st.session_state:
        st.session_state.model = None
        st.session_state.X_columns = None

    if st.button("Train Model"):
        X = df.drop(target, axis=1)
        y = df[target]

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

        model = GaussianNB()
        model.fit(X_train, y_train)

        preds = model.predict(X_test)

        acc = accuracy_score(y_test, preds)

        # Save model
        st.session_state.model = model
        st.session_state.X_columns = X.columns

        st.write("Accuracy:", acc)
        st.write("Confusion Matrix:", confusion_matrix(y_test, preds))
        st.text("Classification Report:\n" + classification_report(y_test, preds))

    # =========================
    # Prediction (FIXED)
    # =========================
    if st.session_state.model is not None:
        st.header("4. Prediction")

        input_data = []
        st.write("Enter values for prediction:")

        for col in st.session_state.X_columns:
            val = st.number_input(f"{col}", value=0.0, key=col)
            input_data.append(val)

        if st.button("Predict"):
            input_array = np.array(input_data).reshape(1, -1)

            pred = st.session_state.model.predict(input_array)[0]
            prob = st.session_state.model.predict_proba(input_array)

            st.write("Prediction:", pred)
            st.write("Probabilities:", prob)

# =========================
# Explanation Section
# =========================
st.header("5. Learning Section")

st.markdown("""
### Naive Bayes Formula

P(C|X) = (P(X|C) * P(C)) / P(X)

- P(C) → Prior Probability  
- P(X|C) → Likelihood  
- P(C|X) → Posterior  

Assumption: Features are independent.
""")