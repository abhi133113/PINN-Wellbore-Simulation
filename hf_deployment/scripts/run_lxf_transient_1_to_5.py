"""
Transient Simulation (Lax-Friedrichs) — All 5 Wells
=====================================================
Upgraded from baseline with:
  - Mod 1: Deviation-aware grid (MD → TVD via .DEV survey)
  - Mod 2: Three-phase mixture properties (oil + gas + water) with Brinkman emulsion
  - Mod 3: Drift-flux slip model (Zuber-Findlay + Taylor bubble)
  - Mod 4: Beggs & Brill flow regime per node + two-phase friction factor
  - Mod 5: Fully integrated source vector in Lax-Friedrichs loop
"""

import os, sys, math, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from pvt_table import PVTTable
import data_parser

# ============================================================
# Well Parameters
# ============================================================
WELLS_PARAMS = {
    "Well-01": {"rate_blpd": 1000, "tubing_id_inch": 2.441, "depth_m": 2900, "thp_psi": 150, "wc": 40, "gor": 200},
    "Well-02": {"rate_blpd": 1372, "tubing_id_inch": 2.441, "depth_m": 2913, "thp_psi": 155, "wc": 37, "gor": 212},
    "Well-03": {"rate_blpd": 947,  "tubing_id_inch": 2.441, "depth_m": 3401, "thp_psi": 153, "wc": 43, "gor": 198},
    "Well-04": {"rate_blpd": 1650, "tubing_id_inch": 2.99,  "depth_m": 2871, "thp_psi": 143, "wc": 55, "gor": 175},
    "Well-05": {"rate_blpd": 1540, "tubing_id_inch": 2.99,  "depth_m": 2808, "thp_psi": 160, "wc": 35, "gor": 205},
}

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
g = 9.81
RHO_OIL_SURFACE   = 850.0
RHO_WATER_SURFACE = 1025.0
RHO_GAS_SURFACE   = 1.2
SIGMA_OIL_GAS     = 0.03
WC_INVERSION      = 0.45

# ============================================================
# Core Functions
# ============================================================
def build_deviation_grid(well_name, N_grid, depth_m_fallback):
    dev_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', f'{well_name}.DEV')
    if not os.path.exists(dev_file): dev_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', f'{well_name}.Dev')

    if os.path.exists(dev_file):
        df_dev, tvd_interp = data_parser.parse_deviation_survey(dev_file)
        if df_dev is not None and not df_dev.empty:
            md_total = df_dev['MD'].max()
            s = np.linspace(0, md_total, N_grid)
            tvd = tvd_interp(s)
            dtvd = np.gradient(tvd, s)
            cos_inc = np.clip(dtvd, 0.0, 1.0)
            inc_rad = np.arccos(cos_inc)
            return s, inc_rad, tvd, md_total

    md_total = depth_m_fallback
    s = np.linspace(0, md_total, N_grid)
    return s, np.zeros(N_grid), s.copy(), md_total


def mixture_properties(P_arr, T_arr, pvt, wc_frac, gor):
    frac_oil_surf   = 1.0 - wc_frac
    frac_water_surf = wc_frac

    rho_o = np.atleast_1d(pvt.oil_density(P_arr, T_arr)).astype(float)
    rho_g = np.atleast_1d(pvt.gas_density(P_arr, T_arr)).astype(float)
    rho_w = 1025.0 * np.ones_like(P_arr)

    mu_o  = np.atleast_1d(pvt.oil_viscosity(P_arr, T_arr)).astype(float) * 1e-3
    mu_g  = np.atleast_1d(pvt.gas_viscosity(P_arr, T_arr)).astype(float) * 1e-3
    mu_w  = 0.5e-3 * np.ones_like(P_arr)

    rho_o = np.maximum(rho_o, 1.0)
    rho_g = np.maximum(rho_g, 0.1)

    Rs = np.atleast_1d(pvt.solution_gor(P_arr, T_arr)).astype(float)
    free_gor = np.maximum(gor - Rs, 0.0)

    mass_o = frac_oil_surf * RHO_OIL_SURFACE
    mass_w = frac_water_surf * RHO_WATER_SURFACE
    mass_g = frac_oil_surf * free_gor * 0.1781 * RHO_GAS_SURFACE

    vol_o = mass_o / rho_o
    vol_g = mass_g / rho_g
    vol_w = mass_w / rho_w
    vol_total = vol_o + vol_g + vol_w + 1e-12

    alpha_g = np.clip(vol_g / vol_total, 0.0, 1.0)
    alpha_o = np.clip(vol_o / vol_total, 0.0, 1.0)
    alpha_w = np.clip(vol_w / vol_total, 0.0, 1.0)

    rho_mix = alpha_g * rho_g + alpha_o * rho_o + alpha_w * rho_w
    liq_total = alpha_o + alpha_w + 1e-12
    alpha_w_in_liq = alpha_w / liq_total

    mu_liq = np.where(alpha_w_in_liq > WC_INVERSION,
                      mu_w * (1.0 - alpha_o / liq_total)**(-2.5),
                      mu_o * (1.0 - alpha_w_in_liq)**(-2.5))
    mu_mix = alpha_g * mu_g + (1.0 - alpha_g) * mu_liq

    return rho_mix, mu_mix, alpha_g, alpha_o, alpha_w

def drift_flux_holdup(alpha_g_input, rho_liq, rho_gas, v_mix, D, inc_at_node, is_slug):
    C0 = np.where(np.abs(inc_at_node) < np.radians(30), 1.2, 1.05)
    Vd_slug = 0.35 * np.sqrt(g * D)
    delta_rho = np.maximum(rho_liq - rho_gas, 1.0)
    Vd_bubbly = 1.53 * (g * SIGMA_OIL_GAS * delta_rho / (rho_liq**2 + 1e-12)) ** 0.25
    Vd_base = np.where(is_slug, Vd_slug, Vd_bubbly)
    Vd = Vd_base * np.cos(inc_at_node)
    
    denom = C0 * v_mix + Vd + 1e-12
    alpha_g_true = (alpha_g_input * np.abs(v_mix)) / np.abs(denom)
    alpha_g_true = np.clip(alpha_g_true, 0.0, 0.98)
    return alpha_g_true, 1.0 - alpha_g_true

def beggs_brill_regime(v_sL, v_sG, D):
    v_m  = v_sL + v_sG + 1e-12
    C_L  = v_sL / v_m
    N_Fr = v_m**2 / (g * D + 1e-12)

    C_L_safe = np.clip(C_L, 1e-6, 1.0 - 1e-6)
    L1 = 316 * C_L_safe ** 0.302
    L2 = 9.252e-4 * C_L_safe ** (-2.4684)
    L3 = 0.10 * C_L_safe ** (-1.4516)
    L4 = 0.5 * C_L_safe ** (-6.738)

    regime = np.ones(len(v_m), dtype=int)
    cond_seg   = ((C_L < 0.01) & (N_Fr < L1)) | ((C_L >= 0.01) & (N_Fr < L2))
    cond_dist  = ((C_L < 0.4)  & (N_Fr >= L1)) | ((C_L >= 0.4) & (N_Fr > L4))
    cond_trans = (C_L >= 0.01) & (N_Fr >= L2) & (N_Fr <= L3)
    cond_ann   = (C_L < 0.25)  & (N_Fr > L1)

    regime[cond_seg] = 0; regime[cond_dist] = 2; regime[cond_trans] = 3; regime[cond_ann] = 4
    return regime, C_L, N_Fr

def two_phase_friction_factor(f_single, C_L, H_L, regime):
    H_L_safe = np.clip(H_L, 1e-6, 1.0)
    y = C_L / (H_L_safe**2 + 1e-12)
    y = np.where(np.abs(y - 1.0) < 1e-3, 1.001, y)

    ln_y = np.log(np.clip(y, 1e-12, None))
    denom = (-0.0523 + 3.182*ln_y - 0.8725*ln_y**2 + 0.01853*ln_y**4 + 1e-12)
    S = np.where(np.abs(denom) < 1e-10, 0.0, ln_y / denom)
    return f_single * np.exp(np.clip(S, -3.0, 3.0))

# ============================================================
# Main Solver (Corrected grid & EOS mapping)
# ============================================================
def run_lax_friedrichs(pvt, params, well_name, N_grid=100, t_end=60.0):
    s_surf, inc_rad_surf, tvd_surf, md_total = build_deviation_grid(well_name, N_grid, params["depth_m"])

    # Map distance from Bottom Hole to Surface (i=0 is Bottom Hole)
    s = np.linspace(0, md_total, N_grid)
    inc_rad = inc_rad_surf[::-1]
    tvd     = tvd_surf[::-1]

    D_m = params["tubing_id_inch"] * 0.0254
    A = math.pi / 4 * D_m**2
    v_init = (params["rate_blpd"] * 0.1589873 / 86400) / A
    wc_frac = params["wc"] / 100.0
    gor = params["gor"]
    THP_psia = params["thp_psi"] + 14.7

    ds = md_total / (N_grid - 1)

    P_sweep = np.linspace(50, 4500, 1000)
    rho_sweep = np.zeros_like(P_sweep)
    T_mid = pvt.get_temperature(tvd[N_grid // 2])

    for i, p_val in enumerate(P_sweep):
        # Apply strict minimum liquid compressibility (1e-3 kg/m3 per psi) to ensure bijective state equation
        rho_sweep[i] = pvt.mixture_density(p_val, T_mid, water_cut_frac=wc_frac) + p_val * 1e-3

    rho_sweep_mono = np.maximum.accumulate(rho_sweep)
    unique_idx = np.unique(rho_sweep_mono, return_index=True)[1]
    rho_clean = rho_sweep_mono[unique_idx]
    P_clean = P_sweep[unique_idx]

    P_of_rho = interp1d(rho_clean, P_clean * 6894.76, kind='linear', fill_value='extrapolate')
    rho_of_P = interp1d(P_clean * 6894.76, rho_clean, kind='linear', fill_value='extrapolate')
    rho_thp = float(rho_of_P(THP_psia * 6894.76))

    # Initialize pressure on hydrostatics, then map exact density via state equation
    P_init = THP_psia + tvd * 850 * g / 6894.76
    Q = np.zeros((2, N_grid))
    for i in range(N_grid):
        Q[0, i] = rho_of_P(min(max(P_init[i] * 6894.76, P_clean.min()*6894.76), P_clean.max()*6894.76))
        Q[1, i] = Q[0, i] * v_init
        
    CFL = 0.8
    t = 0.0
    Q_next = np.zeros_like(Q)

    history_t, history_P, history_rho, history_u = [0.0], [P_of_rho(Q[0, :].copy())/6894.76], [Q[0, :].copy()], [Q[1, :].copy() / Q[0, :].copy()]
    
    step_idx = 0
    while t < t_end:
        rho = Q[0, :]
        rhou = Q[1, :]
        u = rhou / (rho + 1e-12)

        P_cur_psia = P_of_rho(rho) / 6894.76
        T_cur = np.array([pvt.get_temperature(d) for d in tvd])

        _, mu_mix, alpha_g, alpha_o, alpha_w = mixture_properties(P_cur_psia, T_cur, pvt, wc_frac, gor)

        v_sG = alpha_g * np.abs(u)
        v_sL = (1.0 - alpha_g) * np.abs(u)
        regime, C_L, N_Fr = beggs_brill_regime(v_sL, v_sG, D_m)

        rho_liq = np.where(alpha_g < 1.0, (alpha_o * 850.0 + alpha_w * 1025.0) / (alpha_o + alpha_w + 1e-12), 850.0)
        rho_gas_arr = np.where(rho * alpha_g > 1e-6, rho * alpha_g / (alpha_g + 1e-12), 1.2)
        alpha_g_true, H_L = drift_flux_holdup(alpha_g, rho_liq, rho_gas_arr, u, D_m, inc_rad, regime==1)

        Re = rho * np.abs(u) * D_m / (mu_mix + 1e-12)
        f_single = np.where(Re < 2300, 64.0 / np.clip(Re, 1.0, None), 0.3164 * np.clip(Re, 1.0, None)**(-0.25))
        f_tp = two_phase_friction_factor(f_single, C_L, H_L, regime)

        # Dynamic c_sound for rigorous CFL stability
        c_sound = np.sqrt(np.clip(np.gradient(P_clean * 6894.76, rho_clean).max(), 1000**2, 5000**2))
        dt = CFL * ds / (np.abs(u).max() + c_sound)
        dt = min(dt, 0.5)

        P = P_of_rho(rho)
        F0 = rhou
        F1 = rhou * u + P

        S0 = np.zeros(N_grid)
        g_eff = g * np.cos(inc_rad)
        S1_gravity_only = -rho * g_eff

        Q_next[0, 1:-1] = 0.5 * (Q[0, 0:-2] + Q[0, 2:]) - (dt / (2 * ds)) * (F0[2:] - F0[0:-2]) + dt * S0[1:-1]
        
        # Semi-implicit friction to guarantee numerical stability for stiff sources
        Q_1_star = 0.5 * (Q[1, 0:-2] + Q[1, 2:]) - (dt / (2 * ds)) * (F1[2:] - F1[0:-2]) + dt * S1_gravity_only[1:-1]
        tau_fric = (f_tp * np.abs(u)) / (2 * D_m)
        Q_next[1, 1:-1] = Q_1_star / (1.0 + dt * tau_fric[1:-1])

        # 0th-order boundary conditions (Bottom Hole = 0)
        Q_next[1, 0] = Q[1, 0]
        Q_next[0, 0] = Q_next[0, 1]

        # 0th-order boundary conditions (Surface = N_grid - 1)
        Q_next[0, -1] = rho_thp
        Q_next[1, -1] = Q_next[1, -2]

        Q_next[0, :] = np.clip(Q_next[0, :], rho_clean.min(), rho_clean.max())
        Q = Q_next.copy()
        
        step_idx += 1
        t += dt
        if step_idx % 500 == 0:
            print(f"      [Progress] t={t:.1f}s / {t_end:.1f}s | dt={dt:.4f}")

        if t >= len(history_t) * 5.0:
            rho_snap = Q[0, :].copy()
            history_t.append(t)
            history_P.append(P_of_rho(rho_snap) / 6894.76)
            history_rho.append(rho_snap)
            history_u.append(Q[1, :].copy() / rho_snap)

    rho_final = Q[0, :].copy()
    P_final_psia = P_of_rho(rho_final) / 6894.76
    gas_frac = [pvt.gas_fraction(float(P_final_psia[i]), float(T_cur[i])) for i in range(N_grid)]

    return {'tvd': tvd, 'P_psia': P_final_psia, 'rho': rho_final, 'u': Q[1]/Q[0], 'gas_frac': gas_frac, 'history_t': history_t, 'history_P': history_P, 'history_rho': history_rho, 'history_u': history_u, 'depth_m': params['depth_m'], 'tvd_at_node': tvd}


def validate_against_field(well_name, tvd_arr, P_psia_arr):
    csv_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', f'{well_name}.csv')
    df_field = data_parser.parse_well_data(csv_file)
    dev_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', f'{well_name}.DEV')
    if not os.path.exists(dev_file): dev_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', f'{well_name}.Dev')
        
    df_dev, tvd_interp = data_parser.parse_deviation_survey(dev_file)
    if df_field.empty or tvd_interp is None: return None, None, None, None

    df_field['TVD_m'] = tvd_interp(df_field['MD_m'])
    df_field['Pressure_psia'] = df_field['Pressure_psi']

    valid = np.isfinite(tvd_arr) & np.isfinite(P_psia_arr)
    sort_idx = np.argsort(tvd_arr[valid])
    f_sim = interp1d(tvd_arr[valid][sort_idx], P_psia_arr[valid][sort_idx], kind='linear', fill_value='extrapolate')
    df_field['Sim_P_psia'] = f_sim(df_field['TVD_m'])

    err = df_field['Sim_P_psia'] - df_field['Pressure_psia']
    return float(np.abs(err).mean()), float((np.abs(err)/df_field['Pressure_psia']).mean()*100), float(np.sqrt((err**2).mean())), df_field

def main():
    print("=" * 70)
    print("1D Transient Simulation (Lax-Friedrichs) — Upgraded — Wells 01–05")
    print("=" * 70)

    pvt = PVTTable(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'PVT Export.xlsx'))
    all_res = []

    for well, params in WELLS_PARAMS.items():
        print(f"\n{'='*60}\n  {well}")
        t0 = time.time()
        res = run_lax_friedrichs(pvt, params, well, N_grid=100, t_end=60.0)
        print(f"  Simulation: {time.time()-t0:.1f}s | BHP={res['P_psia'][0]:.0f} psia | THP={res['P_psia'][-1]:.0f} psia")

        mae, mape, rmse, df_field = validate_against_field(well, res['tvd'], res['P_psia'])
        if mape is not None:
            print(f"  Validation: MAE={mae:.1f} psi | MAPE={mape:.2f}% | RMSE={rmse:.1f} psi")
            all_res.append({'Well': well, 'MAE_psi': mae, 'MAPE_%': mape, 'RMSE_psi': rmse, 'BHP_psia': float(res['P_psia'][0]), 'THP_psia': float(res['P_psia'][-1])})

        fig, axes = plt.subplots(1, 3, figsize=(20, 9))
        tvd_arr = res['tvd']
        for j in range(len(res['history_t'])):
            if j % max(1, len(res['history_t']) // 5) == 0 or j == len(res['history_t']) - 1:
                axes[0].plot(res['history_P'][j], tvd_arr, color='#3498db' if j < len(res['history_t'])-1 else '#2c3e50', linewidth=1.5 if j < len(res['history_t'])-1 else 3.0, alpha=0.3 if j < len(res['history_t'])-1 else 1.0, label=f"t={res['history_t'][j]:.0f}s")
        if df_field is not None: axes[0].scatter(df_field['Pressure_psia'], df_field['TVD_m'], c='#e74c3c', s=60, edgecolors='white', label='Field', zorder=5)
        axes[0].invert_yaxis(); axes[0].set_title('VLP Profile'); axes[0].legend(); axes[0].grid(True, alpha=0.3)
        
        axes[1].plot(res['rho'], tvd_arr, 'k-', lw=3.5, label='Mixture Density')
        axes[1].invert_yaxis(); axes[1].grid(True, alpha=0.3); axes[1].legend(); axes[1].set_title('In-Situ Mixture Density')
        
        axes[2].plot(res['gas_frac'], tvd_arr, 'r-', lw=2.5, label='Free Gas Vol Frac')
        axes[2].plot([1-g for g in res['gas_frac']], tvd_arr, 'b-', lw=2.5, label='Liquid Vol Frac')
        axes[2].invert_yaxis(); axes[2].grid(True, alpha=0.3); axes[2].legend(); axes[2].set_title('Phase Evolution')

        plt.suptitle(f'{well} Stabilized Profile | MAPE={mape:.1f}% | RMSE={rmse:.0f} psi', fontsize=15, fontweight='bold')
        plt.savefig(os.path.join(OUT_DIR, f"{well}_LxF_Upgraded_Result.png"), dpi=200, bbox_inches='tight')
        plt.close()

    df_res = pd.DataFrame(all_res)
    df_res.to_csv(os.path.join(OUT_DIR, "LxF_upgraded_validation_1_to_5.csv"), index=False)
    
    if not df_res.empty:
        fig, ax = plt.subplots(figsize=(10, 6))
        x = np.arange(len(df_res))
        ax.bar(x - 0.175, df_res['MAPE_%'], 0.35, label='MAPE (%)', color='#3498db')
        ax.bar(x + 0.175, df_res['RMSE_psi'], 0.35, label='RMSE (psi)', color='#e74c3c')
        ax.set_xticks(x); ax.set_xticklabels(df_res['Well']); ax.axhline(10, color='green', linestyle='--')
        ax.legend(); ax.grid(True, alpha=0.3, axis='y'); ax.set_title('Upgraded LxF Validation (10% Tolerance)')
        plt.savefig(os.path.join(OUT_DIR, "LxF_Upgraded_Validation_Chart.png"), dpi=200)
        plt.close()

    print("\nFINAL VALIDATION SUMMARY")
    print(df_res.to_string(index=False))
    if not df_res.empty: print(f"\nAverage MAPE: {df_res['MAPE_%'].mean():.2f}%\nSTATUS: {'PASS' if df_res['MAPE_%'].mean() < 10 else 'Review'}")

if __name__ == "__main__": main()
