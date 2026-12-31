import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
)

st.set_page_config(page_title="RCA P2 - Student Result Prediction", page_icon="📊")
st.title("Student Result Prediction")
st.caption("Logistic Regression")

st.write(
    "Upload the student dataset to train the model and predict a student's result."
)

uploaded_file = st.file_uploader(
    "Upload student_dropout_dataset.csv",
    type=["csv"],
)

REQUIRED_COLUMNS = [
    "Attendance_Percentage",
    "Assignment_Score",
    "Study_Hours_Per_Week",
    "Result",
]

if uploaded_file is not None:
    try:
        data = pd.read_csv(uploaded_file)

        missing_columns = [col for col in REQUIRED_COLUMNS if col not in data.columns]
        if missing_columns:
            st.error(
                "The CSV is missing these required columns: "
                + ", ".join(missing_columns)
            )
            st.info("Required columns: " + ", ".join(REQUIRED_COLUMNS))
            st.stop()

        data = data[REQUIRED_COLUMNS].dropna()

        if data.empty:
            st.error("The uploaded CSV has no complete rows.")
            st.stop()

        X = data[
            [
                "Attendance_Percentage",
                "Assignment_Score",
                "Study_Hours_Per_Week",
            ]
        ]
        y = data["Result"]

        if y.nunique() < 2:
            st.error("The Result column must contain at least two different classes.")
            st.stop()

        class_counts = y.value_counts()
        if len(data) < 5 or class_counts.min() < 2:
            st.error(
                "The dataset needs at least two records in each Result class "
                "and enough rows for an 80/20 train-test split."
            )
            st.stop()

        st.subheader("Dataset")
        st.write(f"Number of records: {len(data)}")
        st.dataframe(data.head(10), use_container_width=True)

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=42,
            stratify=y,
        )

        model = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("classifier", LogisticRegression(max_iter=1000)),
            ]
        )
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        st.subheader("Model Evaluation")
        accuracy = accuracy_score(y_test, y_pred)
        st.metric("Accuracy", f"{accuracy * 100:.2f}%")

        labels = model.named_steps["classifier"].classes_
        cm = confusion_matrix(y_test, y_pred, labels=labels)
        st.write("Confusion Matrix")
        st.dataframe(
            pd.DataFrame(
                cm,
                index=[f"Actual {label}" for label in labels],
                columns=[f"Predicted {label}" for label in labels],
            ),
            use_container_width=True,
        )

        st.write("Classification Report")
        report = classification_report(
            y_test, y_pred, output_dict=True, zero_division=0
        )
        st.dataframe(
            pd.DataFrame(report).transpose(),
            use_container_width=True,
        )

        st.subheader("Predict a New Student")
        col1, col2 = st.columns(2)
        with col1:
            attendance = st.number_input(
                "Attendance Percentage", min_value=0.0, max_value=100.0, value=85.0
            )
            assignment = st.number_input(
                "Assignment Score", min_value=0.0, max_value=100.0, value=78.0
            )
        with col2:
            study_hours = st.number_input(
                "Study Hours Per Week", min_value=0.0, max_value=168.0, value=12.0
            )

        if st.button("Predict Result", type="primary"):
            new_student = pd.DataFrame(
                [
                    {
                        "Attendance_Percentage": attendance,
                        "Assignment_Score": assignment,
                        "Study_Hours_Per_Week": study_hours,
                    }
                ]
            )
            prediction = model.predict(new_student)[0]
            probabilities = model.predict_proba(new_student)[0]

            st.success(f"Predicted Result: {prediction}")
            probability_df = pd.DataFrame(
                {
                    "Result": labels,
                    "Probability (%)": (probabilities * 100).round(2),
                }
            )
            st.dataframe(probability_df, hide_index=True, use_container_width=True)

    except Exception as error:
        st.error(f"Unable to process the CSV file: {error}")
else:
    st.info("Please upload your student_dropout_dataset.csv file to continue.")
    st.write("The CSV must contain these exact column names:")
    st.code(", ".join(REQUIRED_COLUMNS))
