"""
Steady-State Simulation (RK4) — All 5 Wells
=============================================
Upgraded with deviation-aware physics matching the transient LxF solver:
  - Deviation-aware grid (MD → TVD via .DEV survey, local inclination θ)
  - Three-phase mixture properties (oil + gas + water) with Brinkman emulsion viscosity
  - Drift-flux slip model (Zuber-Findlay + Taylor bubble)
  - Beggs & Brill flow regime detection + two-phase friction factor
  - Solution gas (Rs) tracking for accurate free-gas volume fractions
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

# Import physics modules from the validated transient solver
from run_lxf_transient_1_to_5 import (
    mixture_properties, beggs_brill_regime,
    two_phase_friction_factor, drift_flux_holdup,
    build_deviation_grid,
    SIGMA_OIL_GAS, WC_INVERSION,
    RHO_OIL_SURFACE, RHO_WATER_SURFACE, RHO_GAS_SURFACE
)

import json

_default_wells = {
    "Well-01": {"rate_blpd": 1000, "tubing_id_inch": 2.441, "depth_m": 2900, "thp_psi": 150, "wc": 40, "gor": 200},
    "Well-02": {"rate_blpd": 1372, "tubing_id_inch": 2.441, "depth_m": 2913, "thp_psi": 155, "wc": 37, "gor": 212},
    "Well-03": {"rate_blpd": 947,  "tubing_id_inch": 2.441, "depth_m": 3401, "thp_psi": 153, "wc": 43, "gor": 198},
    "Well-04": {"rate_blpd": 1650, "tubing_id_inch": 2.99,  "depth_m": 2871, "thp_psi": 143, "wc": 55, "gor": 175},
    "Well-05": {"rate_blpd": 1540, "tubing_id_inch": 2.99,  "depth_m": 2808, "thp_psi": 160, "wc": 35, "gor": 205}
}

_env_wells = os.environ.get("WELLS_PARAMS")
WELLS_PARAMS = json.loads(_env_wells) if _env_wells else _default_wells

N = 500
eps = 4.572e-5  # roughness (m)
g = 9.81
out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def run_steady_state(pvt, params, well_name):
    """
    Upgraded RK4 steady-state solver marching along Measured Depth 
    from surface (s=0) to bottom-hole (s=MD_total).
    
    dP/ds = [ rho_mix * g * cos(θ) + f_tp * rho_mix * v² / (2D) ] / 6894.76   [psi/m]
    """
    # Build deviation grid for inclination mapping
    s_grid, inc_rad_grid, tvd_grid, md_total = build_deviation_grid(
        well_name, N + 1, params["depth_m"]
    )

    D_m = params["tubing_id_inch"] * 0.0254
    A = math.pi / 4 * D_m**2
    rate_m3s = params["rate_blpd"] * 0.1589873 / 86400
    v = rate_m3s / A
    wc_frac = params["wc"] / 100.0
    gor = params["gor"]

    ds = md_total / N

    # Create interpolation functions for inclination and TVD at any MD
    inc_interp = interp1d(s_grid, inc_rad_grid, kind='linear', fill_value='extrapolate')
    tvd_interp = interp1d(s_grid, tvd_grid, kind='linear', fill_value='extrapolate')

    # Arrays to store results
    s_arr = np.zeros(N + 1)
    P_arr = np.zeros(N + 1)
    tvd_arr = np.zeros(N + 1)
    rho_mix_arr = np.zeros(N + 1)
    gas_frac_arr = np.zeros(N + 1)

    P_arr[0] = params["thp_psi"] + 14.7  # psia at surface
    s_arr[0] = 0.0
    tvd_arr[0] = float(tvd_interp(0.0))

    def get_dPds(s_val, P_val):
        """Compute dP/ds at a given MD position and pressure."""
        T_val = pvt.get_temperature(float(tvd_interp(s_val)))
        inc_val = float(inc_interp(s_val))

        # Three-phase mixture properties
        P_a = np.atleast_1d(P_val)
        T_a = np.atleast_1d(T_val)
        rho_mix, mu_mix, alpha_g, alpha_o, alpha_w = mixture_properties(
            P_a, T_a, pvt, wc_frac, gor
        )
        rho_m = float(rho_mix[0])
        mu_m  = float(mu_mix[0])
        ag    = float(alpha_g[0])
        ao    = float(alpha_o[0])
        aw    = float(alpha_w[0])

        # Superficial velocities
        v_sG = ag * abs(v)
        v_sL = (1.0 - ag) * abs(v)

        # Flow regime detection
        v_sG_a = np.atleast_1d(v_sG)
        v_sL_a = np.atleast_1d(v_sL)
        regime, C_L, N_Fr = beggs_brill_regime(v_sL_a, v_sG_a, D_m)

        # Drift-flux holdup
        rho_liq = (ao * 850.0 + aw * 1025.0) / (ao + aw + 1e-12) if ag < 1.0 else 850.0
        rho_gas = rho_m * ag / (ag + 1e-12) if ag > 1e-6 else 1.2
        inc_a = np.atleast_1d(inc_val)
        is_slug = (regime == 1)
        alpha_g_true, H_L = drift_flux_holdup(
            np.atleast_1d(ag), np.atleast_1d(rho_liq),
            np.atleast_1d(rho_gas), np.atleast_1d(v),
            D_m, inc_a, is_slug
        )

        # Two-phase friction factor
        Re = rho_m * abs(v) * D_m / (mu_m + 1e-12)
        Re = max(Re, 1.0)
        f_single = 64.0 / Re if Re < 2300 else 0.3164 * Re**(-0.25)
        f_tp_val = float(two_phase_friction_factor(
            np.atleast_1d(f_single), C_L, H_L, regime
        )[0])

        # Gravity along measured depth
        gravity_term = rho_m * g * math.cos(inc_val)

        # Friction pressure loss
        friction_term = f_tp_val * rho_m * v**2 / (2 * D_m)

        # dP/ds in psi/m
        return (gravity_term + friction_term) / 6894.76

    # RK4 Integration from surface to bottom
    for i in range(1, N + 1):
        s_prev = (i - 1) * ds
        P_prev = P_arr[i - 1]

        k1 = get_dPds(s_prev, P_prev)
        k2 = get_dPds(s_prev + ds/2, P_prev + k1*ds/2)
        k3 = get_dPds(s_prev + ds/2, P_prev + k2*ds/2)
        k4 = get_dPds(s_prev + ds, P_prev + k3*ds)
        P_arr[i] = P_prev + (k1 + 2*k2 + 2*k3 + k4)/6 * ds

        s_arr[i] = i * ds
        tvd_arr[i] = float(tvd_interp(s_arr[i]))

    # Compute mixture density and gas fraction at each node for plotting
    for i in range(N + 1):
        T_i = pvt.get_temperature(tvd_arr[i])
        rho_mix_arr[i] = pvt.mixture_density(P_arr[i], T_i, wc_frac)
        gas_frac_arr[i] = pvt.gas_fraction(P_arr[i], T_i)

    return s_arr, tvd_arr, P_arr, rho_mix_arr, gas_frac_arr


def main():
    print("=" * 70)
    print("Steady-State Simulation (RK4) — Upgraded — Wells 01–05")
    print("=" * 70)

    pvt = PVTTable(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'PVT Export.xlsx'))
    results = []

    for well, params in WELLS_PARAMS.items():
        print(f"\n{'='*60}\n  Processing {well}...")

        t0 = time.time()
        s_arr, tvd_arr, P_arr, rho_mix, gas_frac = run_steady_state(pvt, params, well)
        elapsed = time.time() - t0
        liquid_frac = 1.0 - gas_frac

        print(f"  Simulation: {elapsed:.1f}s | BHP={P_arr[-1]:.0f} psia | THP={P_arr[0]:.0f} psia")

        # Validate against field data
        dev_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', f'{well}.DEV')
        if not os.path.exists(dev_file):
            dev_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', f'{well}.Dev')
        csv_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', f'{well}.csv')
        df_field = data_parser.parse_well_data(csv_file)
        df_dev, tvd_field_interp = data_parser.parse_deviation_survey(dev_file)

        rmse_val, mape_val, mae_val = np.nan, np.nan, np.nan
        if not df_field.empty and tvd_field_interp is not None:
            df_field['TVD_m'] = tvd_field_interp(df_field['MD_m'])
            # Field pressure is already in psia (absolute)
            df_field['Pressure_psia'] = df_field['Pressure_psi']

            # Interpolate simulation P(TVD) at field sensor depths
            f_interp = interp1d(tvd_arr, P_arr, kind='linear', fill_value='extrapolate')
            df_field['Sim_P_psia'] = f_interp(df_field['TVD_m'])

            error_psi = df_field['Sim_P_psia'] - df_field['Pressure_psia']
            mae_val = float(np.abs(error_psi).mean())
            mape_val = float((np.abs(error_psi) / df_field['Pressure_psia']).mean() * 100)
            rmse_val = float(np.sqrt((error_psi**2).mean()))

            results.append({
                'Well': well, 'MAE_psi': mae_val, 'MAPE_%': mape_val,
                'RMSE_psi': rmse_val, 'BHP_psia': float(P_arr[-1]),
                'THP_psia': float(P_arr[0])
            })
            print(f"  Validation: MAE={mae_val:.1f} psi | MAPE={mape_val:.2f}% | RMSE={rmse_val:.1f} psi")

        # ===== Plotting =====
        fig, axes = plt.subplots(1, 3, figsize=(20, 9))

        # 1. VLP Pressure Profile
        ax = axes[0]
        ax.plot(P_arr, tvd_arr, 'b-', linewidth=3, label='Flowing Pressure P(z)')
        if not df_field.empty and 'Pressure_psia' in df_field.columns:
            ax.scatter(df_field['Pressure_psia'], df_field['TVD_m'],
                       c='#e74c3c', s=60, edgecolors='white', label='Field Data', zorder=5)
        ax.invert_yaxis()
        ax.set_title('VLP Pressure Profile', fontsize=14, fontweight='bold')
        ax.set_xlabel('Pressure (psia)', fontsize=12)
        ax.set_ylabel('True Vertical Depth (m)', fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.legend()

        # 2. PVT Mixture Density
        ax = axes[1]
        ax.plot(rho_mix, tvd_arr, 'k-', linewidth=3.5, label='PVT Mixture Density')
        ax.invert_yaxis()
        ax.set_title('PVT Mixture Density', fontsize=14, fontweight='bold')
        ax.set_xlabel('Density (kg/m³)', fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.legend()

        # 3. PVT Multiphase Evolution
        ax = axes[2]
        ax.plot(gas_frac, tvd_arr, 'r-', linewidth=2.5, label='Free Gas Vol Fraction')
        ax.plot(liquid_frac, tvd_arr, 'b-', linewidth=2.5, label='Liquid Vol Fraction')
        ax.invert_yaxis()
        ax.set_title('PVT Multiphase Evolution', fontsize=14, fontweight='bold')
        ax.set_xlabel('Volume Fraction', fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.legend()

        plt.suptitle(
            f'{well} Steady-State (Upgraded) | MAPE={mape_val:.1f}% | RMSE={rmse_val:.0f} psi',
            fontsize=15, fontweight='bold'
        )
        plt.tight_layout()
        out_png = os.path.join(out_dir, f"{well}_Dynamic_Proper_Results.png")
        plt.savefig(out_png, dpi=200, bbox_inches='tight')
        plt.close()

    # Save summary CSV
    df_res = pd.DataFrame(results)
    out_csv = os.path.join(out_dir, "Dynamic_RMSE_Summary_1_to_5.csv")
    df_res.to_csv(out_csv, index=False)

    # Bar chart
    if not df_res.empty:
        fig, ax = plt.subplots(figsize=(10, 6))
        x = np.arange(len(df_res))
        ax.bar(x - 0.175, df_res['MAPE_%'], 0.35, label='MAPE (%)', color='#3498db')
        ax.bar(x + 0.175, df_res['RMSE_psi'], 0.35, label='RMSE (psi)', color='#e74c3c')
        ax.set_xticks(x)
        ax.set_xticklabels(df_res['Well'])
        ax.axhline(10, color='green', linestyle='--', label='10% Tolerance')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        ax.set_title('Upgraded Steady-State (RK4) Validation', fontweight='bold')
        for i, bar_val in enumerate(df_res['MAPE_%']):
            ax.text(i - 0.175, bar_val + 0.5, f"{bar_val:.1f}%", ha='center', fontsize=9)
        plt.savefig(os.path.join(out_dir, "Dynamic_RMSE_Chart.png"), dpi=200, bbox_inches='tight')
        plt.close()

    print("\n" + "=" * 70)
    print("FINAL STEADY-STATE VALIDATION SUMMARY")
    print("=" * 70)
    print(df_res.to_string(index=False))
    if not df_res.empty:
        avg_mape = df_res['MAPE_%'].mean()
        print(f"\nAverage MAPE: {avg_mape:.2f}%")
        print(f"STATUS: {'PASS' if avg_mape < 10 else 'Review'}")


if __name__ == "__main__":
    main()
