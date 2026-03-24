import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List

# === Hard-coded Airline Passengers dataset (1949-1960) ===
passengers = [112,118,132,129,121,135,148,148,136,119,104,118,115,126,141,135,125,149,170,170,158,133,114,140,145,150,178,163,172,178,199,199,184,162,146,166,171,180,193,181,183,218,230,242,209,191,172,194,196,196,236,235,229,243,264,272,237,211,180,201,204,188,235,227,234,264,302,293,259,229,203,229,242,233,267,269,270,315,364,347,312,274,237,278,284,277,317,313,318,374,413,405,355,306,271,306,315,301,356,348,355,422,465,467,404,347,305,336,340,318,362,348,363,435,491,505,404,359,310,337,360,342,406,396,420,472,548,559,463,407,362,405,417,391,419,461,472,535,622,606,508,461,390,432]

data = np.array(passengers, dtype=np.float32).reshape(-1, 1)
data_min = float(data.min())
data_max = float(data.max())
data_scaled = (data - data_min) / (data_max - data_min)

look_back = 12
X, y = [], []
for i in range(len(data_scaled) - look_back):
    X.append(data_scaled[i:i + look_back])
    y.append(data_scaled[i + look_back])
X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.float32)
X = torch.from_numpy(X)
y = torch.from_numpy(y)

class LSTMModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=50, num_layers=1):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)
    
    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

model = LSTMModel()
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

# Train once on startup (silent, <10 seconds)
epochs = 200
for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()
    outputs = model(X)
    loss = criterion(outputs, y)
    loss.backward()
    optimizer.step()

app = FastAPI(title="Airline Passengers LSTM Forecaster")

class PredictRequest(BaseModel):
    past_values: List[float]

@app.get("/")
def root():
    return {"message": "Airline Passengers LSTM Forecasting Microservice is live! POST to /predict with exactly 12 past passenger values."}

@app.post("/predict")
def predict(request: PredictRequest):
    if len(request.past_values) != look_back:
        return {"error": f"Must provide exactly {look_back} past values"}
    
    seq = np.array(request.past_values, dtype=np.float32).reshape(-1, 1)
    seq_scaled = (seq - data_min) / (data_max - data_min)
    seq_tensor = torch.from_numpy(seq_scaled.reshape(1, look_back, 1))
    
    model.eval()
    with torch.no_grad():
        pred_scaled = model(seq_tensor)
        pred = float(pred_scaled.item() * (data_max - data_min) + data_min)
    
    return {"next_prediction": round(pred)}