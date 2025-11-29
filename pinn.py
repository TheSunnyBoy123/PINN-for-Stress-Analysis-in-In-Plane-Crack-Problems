import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import math
from data_loader import load_and_process_data

# --------------------- Physics Constants ---------------------
E_MODULUS = 76000.0  # MPa
POISSON_NU = 0.33
MU = E_MODULUS / (2 * (1 + POISSON_NU))
KAPPA = (3 - POISSON_NU) / (1 + POISSON_NU) 

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --------------------- User settings ---------------------
BATCH_SIZE = 2048
LR = 1e-3
EPOCHS = 1000

# --------------------- LEFM Enrichment Functions ---------------------
def get_polar_coordinates(x_tensor, tip_tensor):
    dx = x_tensor[:, 0] - tip_tensor[0]
    dy = x_tensor[:, 1] - tip_tensor[1]
    r = torch.sqrt(dx**2 + dy**2 + 1e-10)
    theta = torch.atan2(dy, dx)
    return r.view(-1, 1), theta.view(-1, 1)

def enrichment_displacement_mode_I(r, theta, K_I, mu, kappa):
    # Implements Eq (27) and (28) from the paper [cite: 227, 230]
    # u_tip = (K_I / 2mu) * sqrt(r/2pi) * ...
    factor = (K_I / (2.0 * mu)) * torch.sqrt(r / (2.0 * math.pi))
    cos_half = torch.cos(theta / 2.0)
    sin_half = torch.sin(theta / 2.0)
    
    # Paper Eq 27: (kappa - cos(theta)) * cos(theta/2) [cite: 227]
    u1_tip = factor * (kappa - torch.cos(theta)) * cos_half
    
    # Paper Eq 28: (kappa - cos(theta)) * sin(theta/2) [cite: 230]
    u2_tip = factor * (kappa - torch.cos(theta)) * sin_half
    
    return u1_tip, u2_tip

# --------------------- Enriched Network (FIXED) ---------------------
class EnrichedPINN(nn.Module):
    def __init__(self, x_mean, x_std, tip_coords=(0.0, 0.0)):
        super().__init__()
        self.tip_coords = torch.tensor(tip_coords, device=device)
        self.x_mean = torch.tensor(x_mean, device=device, dtype=torch.float32)
        self.x_std = torch.tensor(x_std, device=device, dtype=torch.float32)
        
        # Reduced width to 64 to prevent overfitting/noise 
        # Using Tanh as it handles 2nd derivatives better than ReLU for physics
        hidden = 64
        self.net = nn.Sequential(
            nn.Linear(2, hidden),
            nn.Tanh(), 
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 2) 
        )
        
        # --- CRITICAL FIX: Zero Initialization ---
        # Initialize the final layer to zero.
        # This ensures that at Epoch 0, the Network output is 0.0.
        # The model starts as PURE LEFM physics (Williams expansion).
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        
        # Initialize K_I to a reasonable starting guess (e.g., 200 or 300)
        # This parameter is learned automatically [cite: 231]
        self.K_I = nn.Parameter(torch.tensor(300.0, dtype=torch.float32))

    def forward(self, x_scaled):
        # A. Neural Net prediction (The Correction Term)
        uv_nn = self.net(x_scaled)
        
        # B. Enrichment prediction (The Base Physics Term)
        # Unscale to physical units for enrichment
        x_phys = x_scaled * self.x_std + self.x_mean
        r, theta = get_polar_coordinates(x_phys, self.tip_coords)
        u_tip, v_tip = enrichment_displacement_mode_I(r, theta, self.K_I, MU, KAPPA)
        
        # C. Total Displacement = NN + Enrichment 
        u_total = uv_nn[:, 0:1] + u_tip
        v_total = uv_nn[:, 1:2] + v_tip
        
        return u_total, v_total

# --------------------- Stress Helper ---------------------
def compute_stress_from_displacement(u, v, x_scaled, x_std, requires_grad=True):
    # Automatic differentiation to get gradients w.r.t SCALED x
    grads_u = torch.autograd.grad(u, x_scaled, grad_outputs=torch.ones_like(u), create_graph=requires_grad)[0]
    grads_v = torch.autograd.grad(v, x_scaled, grad_outputs=torch.ones_like(v), create_graph=requires_grad)[0]
    
    # Chain rule: du/dx_phys = (du/dx_scaled) * (1/x_std)
    du_dx = grads_u[:, 0:1] / x_std[0]
    du_dy = grads_u[:, 1:2] / x_std[1]
    dv_dx = grads_v[:, 0:1] / x_std[0]
    dv_dy = grads_v[:, 1:2] / x_std[1]
    
    # Strain
    eps_xx = du_dx
    eps_yy = dv_dy
    eps_xy = 0.5 * (du_dy + dv_dx)
    
    # Stress (Plane Stress)
    coeff_normal = E_MODULUS / (1 - POISSON_NU**2)
    coeff_shear = E_MODULUS / (2 * (1 + POISSON_NU))
    
    sig_xx = coeff_normal * (eps_xx + POISSON_NU * eps_yy)
    sig_yy = coeff_normal * (eps_yy + POISSON_NU * eps_xx)
    sig_xy = coeff_shear * (2 * eps_xy)
    
    # Von Mises
    vm_stress = torch.sqrt(sig_xx**2 - sig_xx*sig_yy + sig_yy**2 + 3*sig_xy**2 + 1e-8)
    
    return vm_stress

# --------------------- Main Execution ---------------------
if __name__ == "__main__":
    # Load Data (5% subsample to simulate scarcity [cite: 38])
    X_train_t, y_train_t, X_test_t, y_test_t, x_scaler, y_scaler = load_and_process_data(fraction=0.05)
    
    x_mean_2d = x_scaler.mean_[:2]
    x_std_2d = np.sqrt(x_scaler.var_[:2])
    
    train_loader = DataLoader(TensorDataset(X_train_t[:, :2], y_train_t), batch_size=BATCH_SIZE, shuffle=True)
    
    model = EnrichedPINN(x_mean_2d, x_std_2d).to(device)
    
    # Optimizer settings
    optimizer = optim.Adam([
        {'params': model.net.parameters(), 'lr': 1e-3}, # Standard learning rate for weights
        {'params': [model.K_I], 'lr': 1e-1}             # Fast learning rate for K_I scalar
    ])
    
    # Scaler stats for loss
    # Scaler stats for loss
    y_mean = torch.tensor(y_scaler.mean_, dtype=torch.float32, device=device)
    y_std = torch.tensor(np.sqrt(y_scaler.var_), dtype=torch.float32, device=device)
    
    print("Training Enriched PINN (Zero-Initialized)...")
    for epoch in range(1, EPOCHS+1):
        model.train()
        losses = []
        
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            xb.requires_grad = True
            
            # Forward
            u_pred, v_pred = model(xb)
            
            # Compute Stress
            vm_pred_phys = compute_stress_from_displacement(u_pred, v_pred, xb, model.x_std)
            
            # Scale predicted stress to match target distribution
            vm_pred_scaled = (vm_pred_phys - y_mean) / (y_std + 1e-8)
            
            # Loss
            loss = torch.mean((vm_pred_scaled - yb)**2)
            
            optimizer.zero_grad()
            loss.backward()
            
            # Gradient Clipping: Prevents explosion if K_I shifts too fast
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            
            optimizer.step()
            losses.append(loss.item())
            
        if epoch % 10 == 0:
            avg_loss = np.mean(losses)
            print(f"Epoch {epoch:04d} loss={avg_loss:.6e}")
            
    # Save Model
    torch.save(model.state_dict(), "pinn_model.pth")
    print(f"Model saved. Final K_I: {model.K_I.item()}")
