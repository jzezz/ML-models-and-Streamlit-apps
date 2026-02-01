import streamlit as st
import numpy as np
import pandas as pd
from keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="Tesla Stock Price Predictor",
    page_icon="📈",
    layout="centered"
)

st.title("📈 Tesla Stock Price Prediction")
st.write("Simple RNN-based stock price forecasting app")

# -----------------------------
# LOAD MODEL (FIXED)
# -----------------------------
@st.cache_resource
def load_rnn_model():
    model = load_model(
        "simple_rnn_model.h5",
        compile=False  # 🔥 FIXES YOUR ERROR
    )
    return model

rnn_model = load_rnn_model()

# -----------------------------
# LOAD DATA
# -----------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("TSLA.csv")
    df = df[['Date', 'Close']]
    df['Date'] = pd.to_datetime(df['Date'])
    return df

df = load_data()

# -----------------------------
# SCALING
# -----------------------------
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_close = scaler.fit_transform(df[['Close']])

# -----------------------------
# CREATE SEQUENCES
# -----------------------------
def create_sequences(data, time_step=60):
    X = []
    for i in range(time_step, len(data)):
        X.append(data[i-time_step:i, 0])
    return np.array(X)

TIME_STEP = 60
X_input = create_sequences(scaled_close, TIME_STEP)

# reshape for RNN [samples, timesteps, features]
X_input = X_input.reshape(
    X_input.shape[0],
    X_input.shape[1],
    1
)

# -----------------------------
# PREDICTION
# -----------------------------
predictions = rnn_model.predict(X_input)
predictions = scaler.inverse_transform(predictions)

actual_prices = df['Close'].values[TIME_STEP:]

# -----------------------------
# PLOT RESULTS
# -----------------------------
st.subheader("📊 Actual vs Predicted Prices")

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(df['Date'][TIME_STEP:], actual_prices, label="Actual Price")
ax.plot(df['Date'][TIME_STEP:], predictions, label="Predicted Price")
ax.set_xlabel("Date")
ax.set_ylabel("Price ($)")
ax.legend()

st.pyplot(fig)

# -----------------------------
# NEXT DAY PREDICTION
# -----------------------------
st.subheader("🔮 Next Day Price Prediction")

last_60_days = scaled_close[-TIME_STEP:]
last_60_days = last_60_days.reshape(1, TIME_STEP, 1)

next_day_price = rnn_model.predict(last_60_days)
next_day_price = scaler.inverse_transform(next_day_price)

st.success(f"📌 Predicted Next Day Closing Price: **${next_day_price[0][0]:.2f}**")

# -----------------------------
# DATA PREVIEW
# -----------------------------
with st.expander("📄 View Raw Data"):
    st.dataframe(df.tail())
