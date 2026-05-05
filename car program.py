import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ================================
# LOAD DATASET
# ================================
df = pd.read_excel(r"D:\documentation\car program\indian_preowned_car_dataset.xlsx")

st.set_page_config(page_title="Indian Car Price Predictor", layout="centered")
st.title("🚘 Indian Pre-Owned Car Price Prediction (Linear Regression)")
st.write("Predict car prices using your dataset with Linear Regression — no saved models required!")

# Drop missing values for safety
df = df.dropna(subset=['Brand', 'Body Type', 'Transmission', 'Odometer (KM)', 'Model Year', 'Selling_Price'])

# ================================
# ENCODE CATEGORICAL COLUMNS
# ================================
le_brand = LabelEncoder()
le_body = LabelEncoder()
le_trans = LabelEncoder()
le_color = LabelEncoder()

df['Brand'] = le_brand.fit_transform(df['Brand'])
df['Body Type'] = le_body.fit_transform(df['Body Type'])
df['Transmission'] = le_trans.fit_transform(df['Transmission'])


# ================================
# FEATURES AND TARGET
# ================================
X = df[['Brand', 'Body Type', 'Transmission', 'Model Year', 'Odometer (KM)']]
y = df['Selling_Price']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Evaluate model
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

# ================================
# USER INPUT
# ================================
st.header("Enter Car Details for Prediction")

brand_name = st.selectbox("Car Brand", le_brand.classes_)
body_name = st.selectbox("Body Type", le_body.classes_)
trans_name = st.selectbox("Transmission", le_trans.classes_)
year = st.number_input("Model Year", min_value=int(df['Model Year'].min()), max_value=int(df['Model Year'].max()), value=int(df['Model Year'].median()), step=1)
odometer = st.number_input("Odometer (KM)", min_value=0, max_value=int(df['Odometer (KM)'].max()), value=int(df['Odometer (KM)'].median()), step=500)

# Encode user input
brand = le_brand.transform([brand_name])[0]
body = le_body.transform([body_name])[0]
trans = le_trans.transform([trans_name])[0]


# ================================
# PREDICTION
# ================================
if st.button("Predict Selling Price"):
    input_data = np.array([[brand, body, trans, year, odometer]])
    predicted_price = model.predict(input_data)[0]
    st.success(f"💰 Estimated Selling Price: ₹ **{int(predicted_price):,}**")

# ================================
# MODEL PERFORMANCE
# ================================
st.subheader("📊 Model Evaluation on Test Data")
st.write(f"**Mean Absolute Error (MAE):** {mae:,.2f}")
st.write(f"**Mean Squared Error (MSE):** {mse:,.2f}")
st.write(f"**R² Score:** {r2:.4f}")

st.markdown("---")
st.caption("Developed with ❤️ using Streamlit and Linear Regression")

