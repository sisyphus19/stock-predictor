import React, { useState } from "react";
import axios from "axios";
import { Line } from "react-chartjs-2";
import {
  Chart as ChartJS,
  LineElement,
  CategoryScale,
  LinearScale,
  PointElement,
  Title,
  Tooltip,
  Legend
} from "chart.js";

ChartJS.register(LineElement, CategoryScale, LinearScale, PointElement, Title, Tooltip, Legend);

function App() {
  const [ticker, setTicker] = useState("");
  const [prediction, setPrediction] = useState(null);
  const [summary, setSummary] = useState(null);
  const [historical, setHistorical] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const handlePredict = async () => {
    setLoading(true);
    setError(null);

    try {
      const response = await axios.post("http://127.0.0.1:5000/predict", { ticker });
      console.log("API Response:", response.data);
      console.log("Historical Prices:", response.data.historical_prices);


      setPrediction(response.data.predicted_prices);
      setSummary(response.data.summary);
      setHistorical({
    dates: response.data.dates || [],
    prices: response.data.historical_prices || []
  });
    } catch (err) {
      setError(err.response ? err.response.data.error : "Server error");
    } finally {
      setLoading(false);
    }
  };

  const handleTrain = async () => {
    try {
      const response = await axios.post("http://127.0.0.1:5000/train", { ticker });
      alert(`Model trained: ${response.data.message}`);
    } catch (err) {
      setError(err.response ? err.response.data.error : "Server error");
    }
  };

  return (
    <div style={{ textAlign: "center", padding: "20px" }}>
      <h1>Stock Price Predictor</h1>
      <input
        type="text"
        placeholder="Enter stock ticker (e.g., AAPL)"
        value={ticker}
        onChange={(e) => setTicker(e.target.value)}
        style={{ padding: "10px", fontSize: "16px", marginRight: "10px" }}
      />
      <button onClick={handlePredict} style={{ padding: "10px 20px", fontSize: "16px", marginRight: "10px" }}>
        Predict
      </button>
      <button onClick={handleTrain} style={{ padding: "10px 20px", fontSize: "16px" }}>
        Train Model
      </button>

      {loading && <p style={{ color: "blue" }}>Loading...</p>}
      {error && <p style={{ color: "red" }}>{error}</p>}

      {/* Summary Section */}
      {summary && (
        <div style={{ marginTop: "20px", padding: "10px", border: "1px solid #ccc", width: "50%", marginLeft: "auto", marginRight: "auto" }}>
          <h3>{ticker.toUpperCase()} Summary</h3>
          <p>Current Price: ${summary.current_price}</p>
          <p>Open: ${summary.open} | High: ${summary.high} | Low: ${summary.low}</p>
          <p>Volume: {summary.volume.toLocaleString()}</p>
        </div>
      )}

      {/* Historical Chart */}
{historical?.dates?.length > 0 && historical?.prices?.length > 0 && (
  <div style={{ width: "80%", margin: "30px auto" }}>
    <h3>Historical Prices (6 months)</h3>
    <Line
      data={{
        labels: historical.dates,
        datasets: [
          {
            label: `Historical Prices for ${ticker}`,
            data: historical.prices.map(Number),
            borderColor: "blue",
            fill: false,
            tension: 0.1
          }
        ]
      }}
      options={{
        responsive: true,
        scales: {
          y: {
            beginAtZero: false
          }
        }
      }}
    />
  </div>
)}

      {/* Predicted Chart */}
      {prediction && (
        <div style={{ width: "80%", margin: "30px auto" }}>
          <h3>Predicted Prices (Next 7 Days)</h3>
          <Line
            data={{
              labels: ["Day 1", "Day 2", "Day 3", "Day 4", "Day 5", "Day 6", "Day 7"],
              datasets: [
                {
                  label: `Predicted Prices for ${ticker}`,
                  data: prediction.map(p => Number(p)),
                  borderColor: "green",
                  fill: false,
                  tension: 0.1
                }
              ]
            }}
            options={{ responsive: true }}
          />
        </div>
      )}
    </div>
  );
}

export default App;
