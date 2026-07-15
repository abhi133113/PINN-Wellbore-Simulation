import os, sys
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from train_pinn import PINN

def main():
    print("Loading Data & Weights for PINN RK4 Validation...")
    
    # 1. Load Data
    data_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'PINN_Training_Data.csv')
    df = pd.read_csv(data_path)
    if df.empty:
        print("Data is empty!")
        return
        
    # Standard exact mapping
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
    Y_true = df[target_cols].values
    
    # Recreate the exact scaler from training (simplified standard scaling over entire set for validation)
    # The training script used random 80% split for std/mean. But to evaluate overall, 
    # we can use entire set mean/std if seed isn't captured, though using full set is acceptable for visualization.
    # To be perfectly rigorous, we apply the exact same logic.
    np.random.seed(42)
    indices = np.random.permutation(len(X))
    split = int(0.8 * len(X))
    train_idx = indices[:split]
    
    x_mean = X[train_idx].mean(axis=0)
    x_std = X[train_idx].std(axis=0) + 1e-8
    y_mean = Y_true[train_idx].mean(axis=0)
    y_std = Y_true[train_idx].std(axis=0) + 1e-8
    
    # Scale ALL X for final predictions plotting
    X_scaled = (X - x_mean) / x_std
    xt_scaled = torch.FloatTensor(X_scaled)
    
    # 2. Load Model
    model = PINN(input_dim=len(input_cols), hidden_dim=128, output_dim=len(target_cols))
    model.load_state_dict(torch.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'PINN_Weights_v1.pth')))
    model.eval()
    
    # 3. Predict & Unscale
    with torch.no_grad():
        preds_scaled = model(xt_scaled).numpy()
    
    Y_pred = preds_scaled * y_std + y_mean
    df['PINN_P_psia'] = Y_pred[:, 0]
    df['PINN_Holdup'] = Y_pred[:, 1]
    df['PINN_Rho_mix'] = Y_pred[:, 2]
    
    # Global metrics
    ss_res = np.sum((Y_true[:, 0] - Y_pred[:, 0])**2)
    ss_tot = np.sum((Y_true[:, 0] - np.mean(Y_true[:, 0]))**2)
    r2_p = 1 - (ss_res / ss_tot)
    mape_p = np.mean(np.abs((Y_true[:, 0] - Y_pred[:, 0]) / Y_true[:, 0])) * 100
    
    print(f"\nGLOBAL VALIDATION METRICS:")
    print(f"Pressure R^2:\t{r2_p:.4f}")
    print(f"Pressure MAPE:\t{mape_p:.2f}%")
    
    # Plot per well
    wells = df['Well'].unique()
    for w in wells:
        d = df[df['Well'] == w].sort_values('TVD_m')
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 8))
        
        # 1. Pressure
        ax = axes[0]
        ax.plot(d['Target_Pressure_psia'], d['TVD_m'], 'k-', lw=4, label='RK4 Steady-State (True)')
        ax.plot(d['PINN_P_psia'], d['TVD_m'], 'r--', lw=2, label='PINN Prediction')
        ax.invert_yaxis()
        ax.set_title("Flowing Pressure", weight='bold')
        ax.set_ylabel("True Vertical Depth (m)")
        ax.set_xlabel("Pressure (psia)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 2. Holdup
        ax = axes[1]
        ax.plot(d['Target_Liquid_Holdup'], d['TVD_m'], 'k-', lw=4)
        ax.plot(d['PINN_Holdup'], d['TVD_m'], 'b--', lw=2)
        ax.invert_yaxis()
        ax.set_title("Liquid Holdup", weight='bold')
        ax.set_xlabel("Volume Fraction (0-1)")
        ax.grid(True, alpha=0.3)
        
        # 3. Density
        ax = axes[2]
        ax.plot(d['Target_Mixture_Density_kgm3'], d['TVD_m'], 'k-', lw=4)
        ax.plot(d['PINN_Rho_mix'], d['TVD_m'], 'g--', lw=2)
        ax.invert_yaxis()
        ax.set_title("Mixture Density", weight='bold')
        ax.set_xlabel("Density (kg/m3)")
        ax.grid(True, alpha=0.3)
        
        w_mape = np.mean(np.abs((d['Target_Pressure_psia'].values - d['PINN_P_psia'].values) / d['Target_Pressure_psia'].values)) * 100
        plt.suptitle(f"PINN RK4 Validation: {w} | Pressure MAPE = {w_mape:.2f}%", fontsize=16, weight='bold')
        plt.tight_layout()
        plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', f'PINN_Val_{w}.png'), dpi=200)
        plt.close()

    print("Success: Generated PINN_Val_*.png for all wells.")

if __name__ == '__main__':
    main()
