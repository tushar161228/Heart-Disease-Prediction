import streamlit as st
import pandas as pd
import joblib

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide"
)

# ---------------- LOAD MODELS ----------------

@st.cache_resource
def load_models():

    models = {
        "KNN": joblib.load("KNN_heart.pkl")
    }

    scaler = joblib.load("scaler.pkl")
    columns = joblib.load("columns.pkl")

    return models, scaler, columns


try:
    models, scaler, expected_columns = load_models()

except Exception as e:
    st.error(f"Error loading model files: {e}")
    st.stop()


# ---------------- HEADER ----------------

st.title("❤️ Heart Disease Prediction")

st.write(
    "Enter patient health information to get predictions "
    "from multiple Machine Learning models."
)

st.divider()


# ---------------- PATIENT INPUT ----------------

st.subheader("👤 Patient Information")

with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("### Personal Details")

        age = st.number_input(
            "Age",
            min_value=18,
            max_value=100,
            value=40
        )

        sex = st.selectbox(
            "Sex",
            ["M", "F"]
        )

        chest_pain = st.selectbox(
            "Chest Pain Type",
            ["ATA", "NAP", "TA", "ASY"]
        )

        resting_bp = st.number_input(
            "Resting Blood Pressure",
            min_value=0,
            max_value=300,
            value=120
        )

        cholesterol = st.number_input(
            "Cholesterol",
            min_value=0,
            max_value=700,
            value=200
        )

    with col2:

        st.markdown("### Medical Details")

        fasting_bs = st.selectbox(
            "Fasting Blood Sugar > 120 mg/dL",
            [0, 1]
        )

        resting_ecg = st.selectbox(
            "Resting ECG",
            ["Normal", "ST", "LVH"]
        )

        max_hr = st.number_input(
            "Maximum Heart Rate",
            min_value=0,
            max_value=250,
            value=150
        )

        exercise_angina = st.selectbox(
            "Exercise-Induced Angina",
            ["Y", "N"]
        )

        oldpeak = st.number_input(
            "Oldpeak (ST Depression)",
            min_value=-5.0,
            max_value=10.0,
            value=1.0,
            step=0.1
        )

        st_slope = st.selectbox(
            "ST Slope",
            ["Up", "Flat", "Down"]
        )

    st.divider()

    submitted = st.form_submit_button(
        "Predict Heart Disease",
        use_container_width=True
    )


# ---------------- PREPROCESS INPUT ----------------

def prepare_input():

    input_data = {
        "Age": age,
        "RestingBP": resting_bp,
        "Cholesterol": cholesterol,
        "FastingBS": fasting_bs,
        "MaxHR": max_hr,
        "Oldpeak": oldpeak
    }

    categorical_values = {
        "Sex": sex,
        "ChestPainType": chest_pain,
        "RestingECG": resting_ecg,
        "ExerciseAngina": exercise_angina,
        "ST_Slope": st_slope
    }

    # Initialize all encoded columns with zero
    for column in expected_columns:
        input_data[column] = 0

    # Set selected categorical values
    for feature, value in categorical_values.items():

        possible_columns = [
            f"{feature}_{value}",
            f"{feature}{value}"
        ]

        for column in possible_columns:

            if column in expected_columns:
                input_data[column] = 1
                break

    # Create dataframe in training column order
    input_df = pd.DataFrame(
        [[input_data.get(col, 0) for col in expected_columns]],
        columns=expected_columns
    )

    return input_df


# ---------------- PREDICTION ----------------

if submitted:

    input_df = prepare_input()

    try:

        # Apply scaler
        scaled_input = scaler.transform(input_df)

        st.divider()

        st.subheader("📊 Prediction Results")

        results = []

        result_columns = st.columns(2)

        for index, (model_name, model) in enumerate(models.items()):

            prediction = model.predict(scaled_input)[0]

            if prediction == 1:
                result = "Heart Disease Detected"
                status = "⚠️ Positive"
            else:
                result = "No Heart Disease Detected"
                status = "✅ Negative"

            probability = None

            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(scaled_input)[0]

                # Find the probability corresponding to class 1
                class_index = list(model.classes_).index(1)

                probability = probabilities[class_index] * 100

            results.append({
                "Model": model_name,
                "Prediction": result,
                "Status": status,
                "Probability": probability
            })

            with result_columns[index % 2]:

                with st.container(border=True):

                    st.markdown(f"### {model_name}")

                    if prediction == 1:
                        st.error(status)
                    else:
                        st.success(status)

                    st.write(result)

                    if probability is not None:

                        st.metric(
                            "Positive Prediction Probability",
                            f"{probability:.2f}%"
                        )

        # ---------------- SUMMARY ----------------

        st.divider()

        st.subheader("📋 Model Comparison")

        results_df = pd.DataFrame(results)

        st.dataframe(
            results_df,
            use_container_width=True,
            hide_index=True
        )

        positive_count = sum(
            r["Prediction"] == "Heart Disease Detected"
            for r in results
        )

        st.info(
            f"{positive_count} out of {len(models)} models "
            "predicted a positive result."
        )

        st.caption(
            "Models may disagree. This comparison is not a "
            "medical diagnosis or a validated estimate of "
            "clinical risk."
        )

    except Exception as e:

        st.error(f"Prediction Error: {e}")


# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "Developed by Tushar Verma 💖| Python | Machine Learning | Streamlit"
)

st.caption(
    "Educational project only. Predictions must not be used "
    "to diagnose, rule out, or make treatment decisions about "
    "heart disease. Consult a qualified healthcare professional."
)