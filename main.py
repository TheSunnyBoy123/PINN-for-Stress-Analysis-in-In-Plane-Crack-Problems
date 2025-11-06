# ==============================================================
# Deep Neural Network for Predicting Von Mises Stress (2D)
# ==============================================================

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
from scipy.interpolate import griddata

# ==============================================================
# 1. Load and clean data
# ==============================================================
df = pd.read_csv("abaqus.csv")
df["X"] = pd.to_numeric(df["X"], errors="coerce")
df["Y"] = pd.to_numeric(df["Y"], errors="coerce")
df["S-Mises"] = pd.to_numeric(df["S-Mises"], errors="coerce")
df = df.dropna(subset=["X", "Y", "S-Mises"])

X = df[["X", "Y"]].values
y = df["S-Mises"].values.reshape(-1, 1)

# ==============================================================
# 2. Scaling
# ==============================================================
x_scaler = StandardScaler()
y_scaler = StandardScaler()
X_scaled = x_scaler.fit_transform(X)
y_scaled = y_scaler.fit_transform(y)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_scaled, test_size=0.2, random_state=42)

# Convert to tensors
X_train_t = torch.tensor(X_train, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.float32)
X_test_t = torch.tensor(X_test, dtype=torch.float32)
y_test_t = torch.tensor(y_test, dtype=torch.float32)

train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=64, shuffle=True)

# ==============================================================
# 3. Neural Network Definition
# ==============================================================
class StressNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(  
            nn.Linear(2, 256),
            nn.Tanh(),
            nn.Linear(256, 256),
            nn.Tanh(),
            nn.Linear(256, 128),
            nn.Tanh(),
            nn.Linear(128, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )
    def forward(self, x):
        return self.layers(x)

model = StressNN()
criterion = nn.MSELoss()
optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)

# ==============================================================
# 4. Training with Early Stopping
# ==============================================================
epochs = 1000
patience = 200
best_loss = float("inf")
counter = 0

for epoch in range(epochs):
    model.train()
    epoch_loss = 0
    for xb, yb in train_loader:
        optimizer.zero_grad()
        preds = model(xb)
        loss = criterion(preds, yb)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item() * xb.size(0)

    epoch_loss /= len(train_loader.dataset)

    if epoch_loss < best_loss:
        best_loss = epoch_loss
        counter = 0
        best_model = model.state_dict()
    else:
        counter += 1
        if counter >= patience:
            print(f"Early stopping at epoch {epoch+1}")
            break

    if (epoch + 1) % 100 == 0:
        print(f"Epoch [{epoch+1}/{epochs}] | Loss: {epoch_loss:.6f}")

model.load_state_dict(best_model)

# ==============================================================
# 5. Evaluation
# ==============================================================
model.eval()
with torch.no_grad():
    y_pred_scaled = model(X_test_t).numpy()

# Inverse-transform predictions
y_pred = y_scaler.inverse_transform(y_pred_scaled)
y_true = y_scaler.inverse_transform(y_test_t.numpy())

mse = mean_squared_error(y_true, y_pred)
mae = mean_absolute_error(y_true, y_pred)
r2 = r2_score(y_true, y_pred)

print("\nEvaluation Results:")
print(f"MSE: {mse:.4f}")
print(f"MAE: {mae:.4f}")
print(f"R²: {r2:.4f}")

# ==============================================================
# 6. Visualization: True vs Predicted Stress Field
# ==============================================================
# Create a regular grid
x = df["X"].values
y = df["Y"].values
stress = df["S-Mises"].values
grid_x, grid_y = np.mgrid[min(x):max(x):300j, min(y):max(y):300j]

# Interpolate ground truth
grid_true = griddata((x, y), stress, (grid_x, grid_y), method="cubic")

# Predict over grid
grid_points = np.column_stack((grid_x.ravel(), grid_y.ravel()))
grid_points_scaled = x_scaler.transform(grid_points)
grid_tensor = torch.tensor(grid_points_scaled, dtype=torch.float32)

with torch.no_grad():
    grid_pred_scaled = model(grid_tensor).numpy()

grid_pred = y_scaler.inverse_transform(grid_pred_scaled)
grid_pred = grid_pred.reshape(grid_x.shape)

# Plot side-by-side comparison
fig, ax = plt.subplots(1, 2, figsize=(14, 6))

cont1 = ax[0].contourf(grid_x, grid_y, grid_true, levels=100, cmap="inferno")
ax[0].set_title("Ground Truth (Interpolated)")
ax[0].set_xlabel("X")
ax[0].set_ylabel("Y")
fig.colorbar(cont1, ax=ax[0])

cont2 = ax[1].contourf(grid_x, grid_y, grid_pred, levels=100, cmap="inferno")
ax[1].set_title("NN Predicted Stress Field")
ax[1].set_xlabel("X")
ax[1].set_ylabel("Y")
fig.colorbar(cont2, ax=ax[1])

plt.suptitle("Von Mises Stress Field Comparison", fontsize=14)
plt.tight_layout()
plt.show()
