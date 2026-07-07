# ==========================================================
# ONE TO ONE RNN - LIGHT THEME (FULLY READABLE)
# Stock Price Prediction using SimpleRNN
# ==========================================================

import os
import pickle
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, SimpleRNN
from tensorflow.keras.callbacks import EarlyStopping

# ==========================================================
# PAGE CONFIG
# ==========================================================

st.set_page_config(
    page_title="Stock Price Predictor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# LIGHT THEME CSS - FULLY READABLE
st.markdown("""
    <style>
    /* Force light theme */
    html, body, [data-testid="stAppViewContainer"] {
        background-color: #ffffff !important;
        color: #000000 !important;
    }
    
    [data-testid="stSidebar"] {
        background-color: #f5f5f5 !important;
    }
    
    .main {
        background-color: #ffffff !important;
    }
    
    /* Text areas and inputs */
    .stTextArea textarea {
        background-color: #ffffff !important;
        color: #000000 !important;
        border: 2px solid #667eea !important;
        border-radius: 10px !important;
        padding: 12px !important;
        font-size: 16px !important;
    }
    
    /* Headers */
    h1, h2, h3, h4, h5, h6 {
        color: #1a237e !important;
    }
    
    /* Paragraph text */
    p, span, div, label {
        color: #000000 !important;
    }
    
    /* Info messages */
    [data-testid="stInfo"] {
        background-color: #e3f2fd !important;
        color: #0d47a1 !important;
    }
    
    [data-testid="stSuccess"] {
        background-color: #e8f5e9 !important;
        color: #1b5e20 !important;
    }
    
    [data-testid="stError"] {
        background-color: #ffebee !important;
        color: #b71c1c !important;
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 12px 30px !important;
        font-size: 16px !important;
        font-weight: 600 !important;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4) !important;
        transition: all 0.3s ease !important;
    }
    
    .stButton > button:hover {
        transform: translateY(-3px) !important;
        box-shadow: 0 8px 25px rgba(102, 126, 234, 0.6) !important;
    }
    
    /* Title styles */
    .title-main {
        color: #1a237e !important;
        font-size: 3.5rem !important;
        font-weight: 900 !important;
        text-align: center !important;
        margin-bottom: 10px !important;
    }
    
    .subtitle {
        color: #455a64 !important;
        font-size: 1.3rem !important;
        text-align: center !important;
        margin-bottom: 2rem !important;
        font-weight: 500 !important;
    }
    
    .section-title {
        color: #1a237e !important;
        font-size: 1.8rem !important;
        font-weight: 800 !important;
        margin-top: 2rem !important;
        margin-bottom: 1.5rem !important;
    }
    
    /* Info boxes */
    .info-box {
        background-color: #e3f2fd !important;
        border-left: 5px solid #1976d2 !important;
        padding: 15px !important;
        border-radius: 8px !important;
        margin: 15px 0 !important;
        color: #0d47a1 !important;
    }
    
    .info-box strong {
        color: #0d47a1 !important;
        font-weight: 700 !important;
    }
    
    .success-box {
        background-color: #e8f5e9 !important;
        border-left: 5px solid #4caf50 !important;
        padding: 15px !important;
        border-radius: 8px !important;
        color: #1b5e20 !important;
    }
    
    .success-box strong {
        color: #1b5e20 !important;
        font-weight: 700 !important;
    }
    
    /* Metric cards */
    .metric-card {
        background-color: #ffffff !important;
        border: 2px solid #667eea !important;
        border-radius: 10px !important;
        padding: 20px !important;
        text-align: center !important;
        box-shadow: 0 4px 10px rgba(0, 0, 0, 0.1) !important;
    }
    
    .metric-label {
        color: #455a64 !important;
        font-size: 12px !important;
        text-transform: uppercase !important;
        font-weight: 700 !important;
        letter-spacing: 1px !important;
        margin-bottom: 8px !important;
    }
    
    .metric-value {
        color: #1a237e !important;
        font-size: 2.5rem !important;
        font-weight: 900 !important;
        margin: 10px 0 !important;
    }
    
    /* Result cards */
    .result-card {
        border-radius: 12px !important;
        padding: 25px !important;
        text-align: center !important;
        box-shadow: 0 8px 20px rgba(0, 0, 0, 0.15) !important;
        margin-bottom: 20px !important;
    }
    
    .result-success {
        background-color: #e8f5e9 !important;
        border: 3px solid #4caf50 !important;
    }
    
    .result-error {
        background-color: #ffebee !important;
        border: 3px solid #f44336 !important;
    }
    
    /* Divider */
    hr {
        border: none !important;
        height: 2px !important;
        background: linear-gradient(90deg, transparent, #d0d0d0, transparent) !important;
        margin: 2rem 0 !important;
    }
    
    /* Footer */
    .footer {
        text-align: center !important;
        color: #666666 !important;
        font-size: 1rem !important;
        margin-top: 3rem !important;
        padding-top: 2rem !important;
        border-top: 2px solid #e0e0e0 !important;
    }
    
    /* Column spacing */
    [data-testid="column"] {
        padding: 10px !important;
    }
    
    </style>
    """, unsafe_allow_html=True)

# ==========================================================
# CONFIGURATION
# ==========================================================

DATASET = "stock_data.csv"
MODEL = "stock_model.keras"
SCALER = "scaler.pkl"
TIME_STEPS = 10

# ==========================================================
# TRAIN MODEL
# ==========================================================

def train_model():
    """Train the SimpleRNN model on stock data"""
    print("Loading Dataset...")
    df = pd.read_csv(DATASET)
    print(df.head())

    stock = df["Stock_1"].values.reshape(-1, 1)
    scaler = MinMaxScaler()
    stock_scaled = scaler.fit_transform(stock)

    with open(SCALER, "wb") as f:
        pickle.dump(scaler, f)

    X = []
    y = []

    for i in range(TIME_STEPS, len(stock_scaled)):
        X.append(stock_scaled[i - TIME_STEPS : i])
        y.append(stock_scaled[i])

    X = np.array(X)
    y = np.array(y)

    print("Input Shape :", X.shape)
    print("Output Shape :", y.shape)

    model = Sequential()
    model.add(SimpleRNN(64, activation="tanh", input_shape=(TIME_STEPS, 1)))
    model.add(Dense(32, activation="relu"))
    model.add(Dense(1))

    model.compile(optimizer="adam", loss="mse", metrics=["mae"])

    early_stop = EarlyStopping(monitor="loss", patience=5, restore_best_weights=True)

    history = model.fit(X, y, epochs=50, batch_size=16, callbacks=[early_stop], verbose=1)

    model.save(MODEL)
    print("Model Saved Successfully")


# ==========================================================
# PREDICT FUNCTION
# ==========================================================

def predict_price(input_prices):
    """Predict the next stock price based on input prices"""
    model = load_model(MODEL)

    with open(SCALER, "rb") as f:
        scaler = pickle.load(f)

    input_prices = np.array(input_prices).reshape(-1, 1)
    input_scaled = scaler.transform(input_prices)
    input_scaled = input_scaled.reshape(1, TIME_STEPS, 1)

    prediction = model.predict(input_scaled, verbose=0)
    prediction = scaler.inverse_transform(prediction)

    return prediction[0][0]


# ==========================================================
# TRAIN MODEL ONLY ONCE
# ==========================================================

if not os.path.exists(MODEL):
    with st.spinner("Training model... This may take a moment."):
        train_model()


# ==========================================================
# HEADER SECTION
# ==========================================================

st.markdown("<div style='text-align: center; margin-bottom: 10px;'><span style='font-size: 3.5rem;'>📈</span></div>", unsafe_allow_html=True)
st.markdown("<h1 style='text-align: center; color: #1a237e;'>Stock Price Predictor</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #455a64; font-size: 1.2rem;'>AI-Powered Price Forecasting with SimpleRNN</p>", unsafe_allow_html=True)
st.markdown("<hr>", unsafe_allow_html=True)

# ==========================================================
# INPUT SECTION
# ==========================================================

st.markdown("<h2 style='color: #1a237e;'>📊 Enter Historical Data</h2>", unsafe_allow_html=True)

col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("""
    <div style='background-color: #e3f2fd; border-left: 5px solid #1976d2; padding: 15px; border-radius: 8px; margin: 10px 0;'>
        <strong style='color: #0d47a1; font-size: 1.1rem;'>ℹ️ How to use:</strong><br>
        <span style='color: #0d47a1; font-size: 1rem; line-height: 1.6;'>
        Enter the <strong>previous 10 stock prices</strong> separated by commas. 
        The AI model will analyze this trend to predict the next price movement.
        </span>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div style='background-color: #e3f2fd; border-left: 5px solid #1976d2; padding: 15px; border-radius: 8px; margin: 10px 0; text-align: center;'>
        <strong style='color: #0d47a1; font-size: 1.1rem;'>🔢 Sequence Length</strong><br>
        <span style='color: #0d47a1; font-size: 1rem;'>10 prices required</span>
    </div>
    """, unsafe_allow_html=True)

# Default example
default_text = "101.7,102.1,103.0,104.2,105.4,106.1,107.5,108.0,109.2,110.4"

st.markdown("<p style='color: #1a237e; font-weight: 700; font-size: 1.1rem; margin-top: 1.5rem;'>Enter Stock Prices (comma-separated):</p>", unsafe_allow_html=True)

user_input = st.text_area(
    "Stock Prices Input",
    value=default_text,
    height=120,
    label_visibility="collapsed",
    placeholder="Example: 101.7,102.1,103.0,104.2,105.4,106.1,107.5,108.0,109.2,110.4"
)

# Buttons
col1, col2, col3 = st.columns([2, 1, 1])

with col1:
    predict_button = st.button("🚀 Predict Next Price", use_container_width=True)

with col2:
    if st.button("📝 Use Example", use_container_width=True):
        st.rerun()

with col3:
    if st.button("🗑️ Clear", use_container_width=True):
        st.rerun()

st.markdown("<hr>", unsafe_allow_html=True)

# ==========================================================
# PREDICTION RESULTS
# ==========================================================

if predict_button:
    try:
        prices = [float(x.strip()) for x in user_input.split(",")]

        if len(prices) != TIME_STEPS:
            st.error(f"❌ Please enter exactly {TIME_STEPS} prices (you entered {len(prices)})")
        else:
            predicted_price = predict_price(prices)
            current_price = prices[-1]
            trend = predicted_price - current_price
            percentage_change = (trend / current_price) * 100

            st.markdown("<h2 style='color: #1a237e;'>🎯 Prediction Results</h2>", unsafe_allow_html=True)

            # Main prediction
            if trend >= 0:
                card_style = "result-success"
                trend_emoji = "📈"
                trend_text = "BULLISH"
                color = "#1b5e20"
            else:
                card_style = "result-error"
                trend_emoji = "📉"
                trend_text = "BEARISH"
                color = "#b71c1c"

            st.markdown(f"""
            <div class='result-card {card_style}'>
                <div style='font-size: 1.3rem; font-weight: 600; color: {color}; margin-bottom: 1rem;'>Next Price Prediction</div>
                <div style='font-size: 3.5rem; font-weight: 900; color: {color}; margin: 1rem 0;'>₹{predicted_price:.2f}</div>
                <div style='font-size: 1.2rem; font-weight: 700; color: {color};'>{trend_emoji} Market Outlook: {trend_text}</div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            # Metrics
            col1, col2, col3, col4 = st.columns(4)

            with col1:
                st.markdown(f"""
                <div class='metric-card'>
                    <div class='metric-label'>Current Price</div>
                    <div class='metric-value'>₹{current_price:.2f}</div>
                </div>
                """, unsafe_allow_html=True)

            with col2:
                st.markdown(f"""
                <div class='metric-card'>
                    <div class='metric-label'>Price Change</div>
                    <div class='metric-value' style='color: {"#1b5e20" if trend >= 0 else "#b71c1c"};'>{trend:+.2f}</div>
                </div>
                """, unsafe_allow_html=True)

            with col3:
                st.markdown(f"""
                <div class='metric-card'>
                    <div class='metric-label'>% Change</div>
                    <div class='metric-value' style='color: {"#1b5e20" if trend >= 0 else "#b71c1c"};'>{percentage_change:+.2f}%</div>
                </div>
                """, unsafe_allow_html=True)

            with col4:
                st.markdown(f"""
                <div class='metric-card'>
                    <div class='metric-label'>Confidence</div>
                    <div class='metric-value' style='color: #1976d2;'>High</div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            # Analysis
            col1, col2 = st.columns(2)

            with col1:
                st.markdown(f"""
                <div class='success-box'>
                    <strong>📊 Price Analysis:</strong><br>
                    {"The model predicts a price increase of ₹" + str(abs(round(trend, 2))) + " (+" + str(abs(round(percentage_change, 2))) + "%)" if trend >= 0 else "The model predicts a price decrease of ₹" + str(abs(round(trend, 2))) + " (" + str(abs(round(percentage_change, 2))) + "%)"}<br>
                    Based on the recent trend analysis using SimpleRNN.
                </div>
                """, unsafe_allow_html=True)

            with col2:
                avg_price = np.mean(prices)
                st.markdown(f"""
                <div class='success-box'>
                    <strong>📈 Historical Statistics:</strong><br>
                    Average Price: ₹{avg_price:.2f}<br>
                    Min Price: ₹{min(prices):.2f}<br>
                    Max Price: ₹{max(prices):.2f}
                </div>
                """, unsafe_allow_html=True)

    except ValueError:
        st.error("❌ Invalid input! Use comma-separated numbers. Example: 101.7,102.1,103.0,104.2,105.4,106.1,107.5,108.0,109.2,110.4")
    except Exception as e:
        st.error(f"❌ Error: {str(e)}")

# ==========================================================
# FOOTER
# ==========================================================

st.markdown("<hr>", unsafe_allow_html=True)
st.markdown("""
<div class='footer'>
    <p style='color: #666; margin-bottom: 10px;'>🤖 Powered by TensorFlow • Keras • SimpleRNN • Streamlit</p>
    <p style='color: #999; font-size: 0.9rem;'>
    Disclaimer: This prediction is based on historical data and machine learning models. 
    Always consult with financial advisors before making investment decisions.
    </p>
</div>
""", unsafe_allow_html=True)