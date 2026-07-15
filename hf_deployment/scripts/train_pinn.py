import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np

class PINN(nn.Module):
    def __init__(self, input_dim=16, hidden_dim=64, output_dim=3):
        super(PINN, self).__init__()
        # Standard MLP
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x):
        return self.net(x)

def physics_informed_loss(preds_scaled, targets_scaled, preds_physical, features, alpha_physics=0.5):
    """
    Computes a hybrid loss combining Data MSE and Physics Constraints.
    Features should be unscaled for physical meaning in equations.
    """
    # 1. Data MSE Loss on scaled variables for stable gradients
    mse_loss = nn.MSELoss()(preds_scaled, targets_scaled)
    
    # Extract structural predictions in physical units to apply physics loss
    p_pred = preds_physical[:, 0]
    alpha_L_pred = preds_physical[:, 1]
    rho_mix_pred = preds_physical[:, 2]
    
    # Bound liquid holdup between 0 and 1 via loss penalty
    bound_loss = torch.mean(torch.relu(-alpha_L_pred) + torch.relu(alpha_L_pred - 1.0))
    
    # 2. Physics Constraints
    # Physical Rule 1: Mass Conservation Proxy -> Mixture density mapping
    # Rho_mix ≈ alpha_L * Rho_liquid + (1 - alpha_L) * Rho_gas
    
    rho_o = features[:, 8]
    rho_g = features[:, 9]
    wc = features[:, 6] / 100.0  # Fraction
    rho_w = 1000.0 # Water density assumption
    
    # Re-build liquid density:
    rho_liquid = wc * rho_w + (1 - wc) * rho_o
    
    # Theoretical rho mix derived from predicted holdup
    rho_mix_theoretical = alpha_L_pred * rho_liquid + (1.0 - alpha_L_pred) * rho_g
    
    # Physics Loss measures deviation of the Neural Network's internal 
    # mixture density prediction from the mathematical theoretical density.
    # To handle scales, we can normalize the physics MSE, but here we just apply MSE 
    # and scale alpha_physics accordingly.
    physics_mse = nn.MSELoss()(rho_mix_pred, rho_mix_theoretical)
    
    # Total loss equation
    # We use a relatively high weight on boundary and balance the MSEs
    total_loss = mse_loss + alpha_physics * physics_mse / 1000.0 + 1.0 * bound_loss
    return total_loss, mse_loss, physics_mse

def main():
    print("Loading PINN Training Data...")
    df = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'PINN_Training_Data.csv'))
    df = df.dropna() # Strip away any rows with missing thermodynamic data to prevent NaN loss
    
    # Map features to inputs
    input_cols = [
        'TVD_m', 'Tubing_ID_in', 'Roughness_m', 'Deviation_deg',
        'THP_psi', 'Liquid_Rate_bpd', 'Water_Cut_pct', 'GOR_scf_stb',
        'Base_Oil_Density_kgm3', 'Base_Gas_Density_kgm3', 'Oil_Viscosity_cp',
        'Gas_Viscosity_cp', 'Bubble_Point_psig', 'Rs_scf_stb', 'Bo_rb_stb', 'Bg_ft3_scf'
    ]
    
    target_cols = [
        'Target_Pressure_psia', 
        'Target_Liquid_Holdup', 
        'Target_Mixture_Density_kgm3'
    ]
    
    X = df[input_cols].values
    Y = df[target_cols].values
    
    np.random.seed(42)
    indices = np.random.permutation(len(X))
    split = int(0.8 * len(X))
    train_idx, test_idx = indices[:split], indices[split:]
    
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = Y[train_idx], Y[test_idx]
    
    # Scale inputs/outputs
    x_mean, x_std = X_train.mean(axis=0), X_train.std(axis=0) + 1e-8
    y_mean, y_std = y_train.mean(axis=0), y_train.std(axis=0) + 1e-8
    
    X_train_scaled = (X_train - x_mean) / x_std
    X_test_scaled = (X_test - x_mean) / x_std
    
    y_train_scaled = (y_train - y_mean) / y_std
    y_test_scaled = (y_test - y_mean) / y_std
    
    # PyTorch Tensors
    xt_train = torch.FloatTensor(X_train_scaled)
    yt_train = torch.FloatTensor(y_train_scaled)
    xt_orig = torch.FloatTensor(X_train) # Unscaled for physics loss
    
    model = PINN(input_dim=len(input_cols), hidden_dim=128, output_dim=len(target_cols))
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    
    epochs = 200
    print(f"Training for {epochs} epochs...")
    loss_history = []
    
    y_mean_t = torch.FloatTensor(y_mean)
    y_std_t = torch.FloatTensor(y_std)

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        
        preds_scaled = model(xt_train)
        
        # PROPER DIFFERENTIABLE UNSCALING IN COMPUTATION GRAPH
        # This allows the gradients from the physics loss to flow back into the network
        preds_physical = preds_scaled * y_std_t + y_mean_t
        
        loss, mse_L, phys_L = physics_informed_loss(
            preds_scaled=preds_scaled, 
            targets_scaled=yt_train, 
            preds_physical=preds_physical, 
            features=xt_orig
        )
        
        loss.backward()
        optimizer.step()
        
        loss_val = loss.item()
        loss_history.append({'Epoch': epoch+1, 'Loss': loss_val})
        
        if (epoch+1) % 50 == 0:
            print(f"Epoch {epoch+1}/{epochs} - Loss: {loss_val:.4f}")
            
    # Save Loss History
    pd.DataFrame(loss_history).to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'PINN_Loss_History.csv'), index=False)
            
    print("Training loop complete!")
    print("Saving prototype weights...")
    torch.save(model.state_dict(), os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'PINN_Weights_v1.pth'))

if __name__ == '__main__':
    main()
