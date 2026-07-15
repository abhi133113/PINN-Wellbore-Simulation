import os, sys
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from pvt_table import PVTTable
from run_lxf_transient_1_to_5 import build_deviation_grid
from run_clean_dynamic_1_to_5 import run_steady_state, WELLS_PARAMS

def prepare_nn_data():
    print("Preparing Data for Physics-Informed Neural Network (PINN) via RK4 solver...")
    pvt = PVTTable(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'PVT Export.xlsx'))
    
    all_data = []

    for well, params in WELLS_PARAMS.items():
        print(f"Processing {well}...")
        # 1. Get Simulation base (which acts as Ground Truth target here) from steady_state
        s_arr, tvd_arr, P_arr, rho_mix_arr, gas_frac_arr = run_steady_state(pvt, params, well)
        
        N_pts = len(s_arr)
        
        # 2. Get exact deviations at each node
        s_grid, inc_rad_grid, _, _ = build_deviation_grid(well, 500, params["depth_m"])
        inc_interp = interp1d(s_grid, inc_rad_grid, kind='linear', fill_value='extrapolate')
        inc_rad_arr = inc_interp(s_arr)
        dev_angle = inc_rad_arr * 180.0 / np.pi
        
        # Geometry & Operational Base 
        tubing_id = params['tubing_id_inch']
        roughness = 4.572e-5  # Default pipe roughness
        
        thp_array = np.full(N_pts, params['thp_psi'])
        rate_array = np.full(N_pts, params['rate_blpd'])
        wc_array = np.full(N_pts, params['wc'])
        gor_array = np.full(N_pts, params['gor'])
        
        # Targets (Pressure, Phase Fraction, Density) and PVT State
        for i in range(N_pts):
            P_i = P_arr[i]
            T_i = pvt.get_temperature(tvd_arr[i])
            
            # Feature extraction
            rho_o = pvt.oil_density(P_i, T_i)
            rho_g = pvt.gas_density(P_i, T_i)
            mu_o = pvt.oil_viscosity(P_i, T_i)
            mu_g = pvt.gas_viscosity(P_i, T_i)
            Pb = pvt.bubble_point(T_i)
            Rs = pvt.solution_gor(P_i, T_i)
            Bo = pvt.oil_fvf(P_i, T_i)
            Bg = pvt.gas_fvf(P_i, T_i)
            
            row = {
                'Well': well,
                # === FEATURES: Spatial ===
                'TVD_m': float(tvd_arr[i]),
                'Tubing_ID_in': float(tubing_id),
                'Roughness_m': float(roughness),
                'Deviation_deg': float(dev_angle[i]),
                # === FEATURES: Operational ===
                'THP_psi': float(thp_array[i]),
                'Liquid_Rate_bpd': float(rate_array[i]),
                'Water_Cut_pct': float(wc_array[i]),
                'GOR_scf_stb': float(gor_array[i]),
                # === FEATURES: PVT Thermodynamic ===
                'Base_Oil_Density_kgm3': float(rho_o),
                'Base_Gas_Density_kgm3': float(rho_g),
                'Oil_Viscosity_cp': float(mu_o),
                'Gas_Viscosity_cp': float(mu_g),
                'Bubble_Point_psig': float(Pb),
                'Rs_scf_stb': float(Rs),
                'Bo_rb_stb': float(Bo),
                'Bg_ft3_scf': float(Bg),
                # === TARGETS ===
                'Target_Pressure_psia': float(P_i),
                'Target_Liquid_Holdup': 1.0 - float(gas_frac_arr[i]),
                'Target_Mixture_Density_kgm3': float(rho_mix_arr[i])
            }
            all_data.append(row)
            
    df = pd.DataFrame(all_data)
    out_csv = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'PINN_Training_Data.csv')
    df = df.dropna()
    df.to_csv(out_csv, index=False)
    print(f"Data Prepared and Saved to {out_csv} ({len(df)} samples)")

if __name__ == '__main__':
    prepare_nn_data()
