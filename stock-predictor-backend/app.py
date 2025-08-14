from flask import Flask, jsonify, request
from flask_cors import CORS
from flask_sqlalchemy import SQLAlchemy
from flask_bcrypt import Bcrypt
from flask_jwt_extended import JWTManager, create_access_token
from datetime import datetime
import torch
import torch.nn as nn
import numpy as np
import yfinance as yf
import torch.optim as optim
from sklearn.preprocessing import MinMaxScaler
import os
import pickle
import pandas as pd
import traceback

app = Flask(__name__)
CORS(app)

# ---- Error handler (shows full traceback in server logs) ----
@app.errorhandler(Exception)
def handle_exception(e):
    print("ERROR:", e)
    traceback.print_exc()
    return jsonify({"error": str(e)}), 500

# --------------------
# Config
# --------------------
app.config['SQLALCHEMY_DATABASE_URI'] = 'postgresql://postgres:atharv20@localhost/stock_predictor'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['JWT_SECRET_KEY'] = 'atharv20'

# Initialize Extensions
db = SQLAlchemy(app)
bcrypt = Bcrypt(app)
jwt = JWTManager(app)

# --------------------
# User Model
# --------------------
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(50), unique=True, nullable=False)
    password = db.Column(db.String(200), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

# --------------------
# Routes for Auth
# --------------------
@app.route('/')
def home():
    return jsonify({"message": "Backend connected to DB!"})

@app.route('/auth/register', methods=['POST'])
def register():
    data = request.get_json()
    username = data['username']
    password = data['password']

    if User.query.filter_by(username=username).first():
        return jsonify({"msg": "User already exists"}), 400

    hashed_pw = bcrypt.generate_password_hash(password).decode('utf-8')
    new_user = User(username=username, password=hashed_pw)
    db.session.add(new_user)
    db.session.commit()

    return jsonify({"msg": "User created successfully"}), 201

@app.route('/auth/login', methods=['POST'])
def login():
    data = request.get_json()
    username = data['username']
    password = data['password']

    user = User.query.filter_by(username=username).first()
    if not user or not bcrypt.check_password_hash(user.password, password):
        return jsonify({"msg": "Invalid credentials"}), 401

    token = create_access_token(identity=user.id)
    return jsonify(access_token=token), 200

# --------------------
# LSTM Model Class
# --------------------
class LSTMModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=50, num_layers=2, output_size=1):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # x: (batch, seq_len, input_size)
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])  # (batch, hidden) -> (batch, 1)
        return out

# --------------------
# Globals
# --------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --------------------
# Predict Route
# --------------------
@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        ticker = data.get("ticker")
        days_to_predict = data.get("days", 7)

        if not ticker:
            return jsonify({"error": "Ticker symbol is required"}), 400

        # Check if model and scaler exist
        model_path = f"{ticker}_model.pth"
        scaler_path = f"{ticker}_scaler.pkl"
        if not os.path.exists(model_path) or not os.path.exists(scaler_path):
            return jsonify({"error": "Model not trained for this ticker"}), 400

        # Load scaler
        with open(scaler_path, "rb") as f:
            scaler = pickle.load(f)

        # Load model
        model = LSTMModel().to(device)
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()

        # Get recent data
        df = yf.download(ticker, period="100d", interval="1d")
        if df.empty:
            return jsonify({"error": "No data found for the ticker"}), 400

        closing_prices = df['Close'].values.reshape(-1, 1)
        scaled_data = scaler.transform(closing_prices)

        lookback = 60
        if len(scaled_data) < lookback:
            return jsonify({"error": "Not enough data to make predictions"}), 400

        last_sequence = scaled_data[-lookback:]
        future_predictions = []

        for _ in range(days_to_predict):
            seq_tensor = torch.tensor(last_sequence, dtype=torch.float32).unsqueeze(0).to(device)

            with torch.no_grad():
                pred_scaled = model(seq_tensor).cpu().numpy()[0][0]

            future_predictions.append(pred_scaled)
            last_sequence = np.vstack([last_sequence[1:], [[pred_scaled]]])

        future_predictions = scaler.inverse_transform(
            np.array(future_predictions).reshape(-1, 1)
        ).flatten()

        last_date = df.index[-1]
        predicted_dates = pd.date_range(
            start=last_date + pd.Timedelta(days=1),
            periods=days_to_predict
        ).strftime('%Y-%m-%d').tolist()

        return jsonify({
            "predicted_dates": predicted_dates,
            "predicted_prices": future_predictions.tolist()
        }), 200

    except Exception as e:
        return jsonify({"error": str(e)}), 500



# --------------------
# Train Route
# --------------------
@app.route("/train", methods=["POST"])
def train():
    data = request.get_json()
    ticker = data.get("ticker")

    if not ticker:
        return jsonify({"error": "Ticker not provided"}), 400

    # 1) Load historical data
    df = yf.download(ticker, period="2y", progress=False)
    if df.empty:
        return jsonify({"error": "No data found for ticker"}), 404

    # 2) Scale close prices
    scaler = MinMaxScaler(feature_range=(0, 1))
    close_vals = df[["Close"]].values  # (N, 1)
    scaled_data = scaler.fit_transform(close_vals)  # (N, 1)

    # 3) Prepare sequences
    lookback = 60
    if len(scaled_data) <= lookback:
        return jsonify({"error": f"Not enough data to build sequences (need > {lookback} days)"}), 400

    X_list, y_list = [], []
    for i in range(lookback, len(scaled_data)):
        X_list.append(scaled_data[i - lookback:i, 0])  # (60,)
        y_list.append([scaled_data[i, 0]])             # (1,) wrapped to keep (batch, 1)

    X_np = np.array(X_list)                 # (batch, 60)
    y_np = np.array(y_list)                 # (batch, 1)
    X_np = np.expand_dims(X_np, axis=2)     # (batch, 60, 1) add feature dim

    # 4) Convert to tensors
    X = torch.tensor(X_np, dtype=torch.float32).to(device)  # (batch, 60, 1)
    y = torch.tensor(y_np, dtype=torch.float32).to(device)  # (batch, 1)

    # 5) Define & train model
    model = LSTMModel().to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    epochs = 20
    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        output = model(X)              # (batch, 1)
        loss = criterion(output, y)
        loss.backward()
        optimizer.step()

    # 6) Save model & scaler for this ticker
    torch.save(model.state_dict(), f"{ticker}_model.pth")
    with open(f"{ticker}_scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    return jsonify({
        "message": f"Model trained successfully for {ticker}",
        "final_loss": float(loss.item())
    }), 200

    

if __name__ == '__main__':
    app.run(debug=True)
