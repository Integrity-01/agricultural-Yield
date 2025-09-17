import os
import joblib

import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
import xgboost as xgb
import lightgbm as lgb
import matplotlib.pyplot as plt
import io

st.set_page_config(page_title="Agriculture Yield Prediction System", layout="wide")
st.title("🌾 Agriculture Yield Prediction System")

# Sidebar Inputs
st.sidebar.header("Farm & Soil Inputs")
soil_ph = st.sidebar.number_input("Soil pH", min_value=0.0, max_value=14.0, value=7.0)
nitrogen = st.sidebar.number_input("Nitrogen (N)", min_value=0.0, value=0.0)
phosphorus = st.sidebar.number_input("Phosphorus (P)", min_value=0.0, value=0.0)
potassium = st.sidebar.number_input("Potassium (K)", min_value=0.0, value=0.0)
rainfall = st.sidebar.number_input("Rainfall (mm)", min_value=0.0, value=0.0)
temperature = st.sidebar.number_input("Temperature (°C)", min_value=-10.0, max_value=60.0, value=25.0)
humidity = st.sidebar.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=50.0)

uploaded_file = st.sidebar.file_uploader("Upload Soil Test CSV", type=["csv"])

model_choice = st.sidebar.selectbox("Select Model", ["Random Forest", "XGBoost", "LightGBM"])
train_test_split_ratio = st.sidebar.slider("Train/Test Split", min_value=0.1, max_value=0.9, value=0.7)

# Main Area
st.subheader("Prediction Results")

# Load and display dataset
crop_data = None
try:
    crop_data = pd.read_csv('data/Crop_recommendation.csv')
    st.subheader("Sample Crop Recommendation Data")
    st.dataframe(crop_data.head())
except Exception as e:
    st.warning(f"Could not load dataset: {e}")

# --- Soil Analysis from CSV Upload ---
if uploaded_file is not None:
    try:
        soil_df = pd.read_csv(uploaded_file)
        st.subheader("Soil Analysis from Uploaded CSV")
        st.dataframe(soil_df.head())
        st.write("Summary Statistics:")
        st.dataframe(soil_df.describe())
    except Exception as e:
        st.error(f"Error reading uploaded CSV: {e}")

# --- Crop Recommendation Model ---
crop_pred = None
accuracy = None
model = None
model_path = "models/crop_recommendation_model.joblib"
retrain = st.sidebar.button("Retrain/Reset Model")
if crop_data is not None:
    X = crop_data.drop('label', axis=1)
    y = crop_data['label']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=1-train_test_split_ratio, random_state=42)
    # Retrain or load model
    if retrain and os.path.exists(model_path):
        os.remove(model_path)
        st.warning("Previous model deleted. Retraining...")
    if os.path.exists(model_path):
        model = joblib.load(model_path)
        st.info("Loaded saved crop recommendation model.")
    else:
        if model_choice == "Random Forest":
            model = RandomForestClassifier(random_state=42)
        elif model_choice == "XGBoost":
            model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=42)
        elif model_choice == "LightGBM":
            model = lgb.LGBMClassifier(random_state=42)
        else:
            st.error("Unknown model selected.")
            model = None
        if model is not None:
            model.fit(X_train, y_train)
            joblib.dump(model, model_path)
            st.success("Model trained and saved.")
    if model is not None:
        user_input = pd.DataFrame({
            'N': [nitrogen],
            'P': [phosphorus],
            'K': [potassium],
            'temperature': [temperature],
            'humidity': [humidity],
            'ph': [soil_ph],
            'rainfall': [rainfall]
        })
        crop_pred = model.predict(user_input)[0]
        st.success(f"Recommended Crop: {crop_pred}")
        accuracy = model.score(X_test, y_test)
        st.write(f"Model Accuracy: {accuracy:.2%}")
        # Feature importance plot
        if hasattr(model, 'feature_importances_'):
            fig, ax = plt.subplots()
            importances = model.feature_importances_
            ax.bar(X.columns, importances)
            ax.set_title('Feature Importances (Crop Model)')
            ax.set_ylabel('Importance')
            st.pyplot(fig)

# --- Batch Prediction from Uploaded CSV ---
if uploaded_file is not None:
    try:
        if set(['N','P','K','temperature','humidity','ph','rainfall']).issubset(soil_df.columns):
            if model is not None:
                batch_preds = model.predict(soil_df[['N','P','K','temperature','humidity','ph','rainfall']])
                soil_df['Recommended Crop'] = batch_preds
                st.subheader("Batch Crop Recommendation Results")
                st.dataframe(soil_df)
                # Download batch results
                csv_batch = io.StringIO()
                soil_df.to_csv(csv_batch, index=False)
                st.download_button("Download Batch Results (CSV)", data=csv_batch.getvalue(), file_name="batch_predictions.csv", mime="text/csv")
    except Exception as e:
        st.error(f"Batch prediction error: {e}")

# --- Soil Quality Tips Based on Prediction ---
def get_soil_tips(ph, n, p, k):
    tips = []
    if ph < 5.5:
        tips.append("Soil is acidic. Consider liming.")
    elif ph > 7.5:
        tips.append("Soil is alkaline. Add organic matter or sulfur.")
    else:
        tips.append("Soil pH is optimal.")
    if n < 50:
        tips.append("Nitrogen is low. Use nitrogen-rich fertilizer.")
    if p < 30:
        tips.append("Phosphorus is low. Add phosphate fertilizer.")
    if k < 30:
        tips.append("Potassium is low. Add potash fertilizer.")
    if not tips:
        tips.append("Soil nutrients are balanced.")
    return tips

if crop_pred is not None:
    st.subheader("Soil Quality Tips")
    tips = get_soil_tips(soil_ph, nitrogen, phosphorus, potassium)
    for tip in tips:
        st.write(f"- {tip}")

# --- Yield Prediction (Demo) ---
predicted_yield = None
r2 = None
if crop_data is not None:
    y_yield = crop_data['N']  # Replace with actual yield column if available
    X_yield = crop_data.drop(['label', 'N'], axis=1)
    X_train_y, X_test_y, y_train_y, y_test_y = train_test_split(X_yield, y_yield, test_size=1-train_test_split_ratio, random_state=42)
    reg = RandomForestRegressor(random_state=42)
    reg.fit(X_train_y, y_train_y)
    user_input_yield = pd.DataFrame({
        'P': [phosphorus],
        'K': [potassium],
        'temperature': [temperature],
        'humidity': [humidity],
        'ph': [soil_ph],
        'rainfall': [rainfall]
    })
    predicted_yield = reg.predict(user_input_yield)[0]
    st.info(f"Estimated Yield (demo): {predicted_yield:.2f} (proxy units)")
    r2 = reg.score(X_test_y, y_test_y)
    st.write(f"Yield Model R² Score: {r2:.2%}")
    # Predicted vs Actual plot
    y_pred_test = reg.predict(X_test_y)
    fig2, ax2 = plt.subplots()
    ax2.scatter(y_test_y, y_pred_test, alpha=0.6)
    ax2.set_xlabel('Actual Yield')
    ax2.set_ylabel('Predicted Yield')
    ax2.set_title('Predicted vs Actual Yield')
    st.pyplot(fig2)

# --- Export Predictions ---
if crop_pred is not None and predicted_yield is not None:
    export_df = pd.DataFrame({
        'Recommended Crop': [crop_pred],
        'Estimated Yield (proxy units)': [predicted_yield]
    })
    csv_buffer = io.StringIO()
    export_df.to_csv(csv_buffer, index=False)
    st.sidebar.download_button(
        label="Export Predictions (CSV)",
        data=csv_buffer.getvalue(),
        file_name="predictions.csv",
        mime="text/csv"
    )

st.subheader("Graphs & Visualizations")
st.write("(Graphs will be shown here if not already above)")

st.subheader("Soil Quality Tips")
st.write("(Tips for improving soil quality will be displayed here)")

st.sidebar.toggle("Dark/Light Mode")

# Placeholder for map view
st.write("(Map view of farms will be shown here if GPS data is included)")
# Placeholder for map view
st.write("(Map view of farms will be shown here if GPS data is included)")
