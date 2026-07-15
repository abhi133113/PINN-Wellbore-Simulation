"""
pvt_table.py — 2D Tabular PVT Interpolation Engine
====================================================
Reads the Director's PVT Export.xlsx (EOS flash calculation) and provides
fast 2D (P, T) interpolation for ALL thermodynamic properties.

This replaces the old Standing-correlation-based pvt_temperature.py.

Usage:
    from pvt_table import PVTTable
    pvt = PVTTable("path/to/PVT Export.xlsx")
    rho_oil = pvt.oil_density(P_psia=2000, T_F=200)
    rho_gas = pvt.gas_density(P_psia=500, T_F=150)
    Rs      = pvt.solution_gor(P_psia=1500, T_F=180)
    etc.
"""
import os
import numpy as np
import pandas as pd
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

class PVTTable:
    """
    2D (Pressure, Temperature) interpolation engine for PVT properties.
    Loads all data from the Director's PVT Export.xlsx on construction.
    """

    # Column indices in PVT Export.xlsx (0-based, after skipping header rows)
    COL_T = 0           # Temperature (deg F)
    COL_P = 1           # Pressure (psig)
    COL_GAS_PCT = 3     # Gas Phase (percent)
    COL_OIL_PCT = 4     # Oil Phase (percent)
    COL_GAS_RHO = 8     # Gas Density EOS (kg/m3)
    COL_GAS_MU = 9      # Gas Viscosity (cp)
    COL_GAS_FVF = 11    # Gas FVF (ft3/scf)
    COL_OIL_RHO = 14    # Oil Density EOS (kg/m3)
    COL_OIL_RHO_SK = 15 # Oil Density S.Katz (kg/m3)
    COL_OIL_MU = 16     # Oil Viscosity (cp)
    COL_OIL_FVF = 18    # Oil FVF (RB/STB)
    COL_GOR = 24        # Gas Oil Ratio (scf/STB)
    COL_CGR = 25        # Reservoir CGR (STB/MMscf)
    COL_LIQUID_DROPOUT = 26  # Liquid Dropout (percent)

    def __init__(self, filepath=None):
        if filepath is None:
            filepath = os.path.join(os.path.dirname(__file__), "..", "PVT Export.xlsx")
        
        print(f"Loading PVT Table from: {filepath}")
        raw = pd.read_excel(filepath, sheet_name="Sheet1", header=None)
        
        # Data starts at row 5 (0-indexed)
        data = raw.iloc[5:].copy()
        data.columns = range(data.shape[1])
        data = data.reset_index(drop=True)
        for col in data.columns:
            data[col] = pd.to_numeric(data[col], errors='coerce')
        
        # Drop rows with no temperature or pressure
        data = data.dropna(subset=[self.COL_T, self.COL_P])
        
        self.data = data
        self.temps = np.sort(data[self.COL_T].unique())
        self.n_temps = len(self.temps)
        self.P_min = data[self.COL_P].min()
        self.P_max = data[self.COL_P].max()
        self.T_min = self.temps.min()
        self.T_max = self.temps.max()
        
        # Build interpolators for each property
        # We need (P_psig, T_F) as coordinates
        coords = data[[self.COL_P, self.COL_T]].values  # (N, 2)
        
        self._interp = {}
        self._nearest = {}
        properties = {
            'oil_rho':   self.COL_OIL_RHO,
            'oil_mu':    self.COL_OIL_MU,
            'oil_fvf':   self.COL_OIL_FVF,
            'gas_rho':   self.COL_GAS_RHO,
            'gas_mu':    self.COL_GAS_MU,
            'gas_fvf':   self.COL_GAS_FVF,
            'gor':       self.COL_GOR,
            'gas_pct':   self.COL_GAS_PCT,
            'oil_pct':   self.COL_OIL_PCT,
        }
        
        for name, col_idx in properties.items():
            vals = data[col_idx].values
            mask = ~np.isnan(vals)
            if mask.sum() > 3:
                self._interp[name] = LinearNDInterpolator(coords[mask], vals[mask])
                self._nearest[name] = NearestNDInterpolator(coords[mask], vals[mask])
            else:
                self._interp[name] = None
                self._nearest[name] = None
        
        # Detect bubble points at each temperature
        self._bubble_points = {}
        for t in self.temps:
            subset = data[data[self.COL_T] == t].sort_values(self.COL_P, ascending=False)
            prev_gas = 0.0
            prev_p = 0.0
            for _, row in subset.iterrows():
                gas = row[self.COL_GAS_PCT]
                if pd.isna(gas):
                    gas = 0.0
                p = row[self.COL_P]
                if prev_gas == 0 and gas > 0:
                    self._bubble_points[t] = (prev_p + p) / 2
                    break
                prev_gas = gas
                prev_p = p
        
        print(f"  Loaded: {len(data)} data points, {self.n_temps} temperatures")
        print(f"  T range: {self.T_min:.1f} - {self.T_max:.1f} °F")
        print(f"  P range: {self.P_min:.1f} - {self.P_max:.1f} psig")
        print(f"  Bubble points detected at {len(self._bubble_points)} temperatures")
        print("  PVT Table ready.")

    def _query(self, name, P_psig, T_F):
        """Query a property at (P_psig, T_F) using linear interpolation with nearest-neighbor fallback."""
        # Sanitize inputs: replace NaNs/Infs with safe boundaries to prevent returning unphysical 0.0
        P_safe = np.nan_to_num(P_psig, nan=self.P_max, posinf=self.P_max, neginf=self.P_min)
        T_safe = np.nan_to_num(T_F, nan=self.T_max, posinf=self.T_max, neginf=self.T_min)
        
        # Clamp to data range
        P_c = np.clip(P_safe, self.P_min, self.P_max)
        T_c = np.clip(T_safe, self.T_min, self.T_max)
        
        interp = self._interp.get(name)
        nearest = self._nearest.get(name)
        if interp is None:
            return np.nan
        
        val = interp(P_c, T_c)
        if np.isscalar(val) or np.ndim(val) == 0:
            if np.isnan(val) and nearest is not None:
                val = nearest(P_c, T_c)
            return float(val)
        else:
            mask = np.isnan(val)
            if mask.any() and nearest is not None:
                val[mask] = nearest(P_c[mask], T_c[mask])
            return val

    # ============= PUBLIC API =============
    
    def oil_density(self, P_psia, T_F):
        """Oil density in kg/m3 at given pressure (psia) and temperature (°F)."""
        P_psig = P_psia - 14.7
        return self._query('oil_rho', P_psig, T_F)
    
    def oil_viscosity(self, P_psia, T_F):
        """Oil viscosity in centipoise."""
        P_psig = P_psia - 14.7
        return self._query('oil_mu', P_psig, T_F)
    
    def oil_fvf(self, P_psia, T_F):
        """Oil Formation Volume Factor Bo (RB/STB)."""
        P_psig = P_psia - 14.7
        return self._query('oil_fvf', P_psig, T_F)
    
    def gas_density(self, P_psia, T_F):
        """Gas density in kg/m3."""
        P_psig = P_psia - 14.7
        return self._query('gas_rho', P_psig, T_F)
    
    def gas_viscosity(self, P_psia, T_F):
        """Gas viscosity in centipoise."""
        P_psig = P_psia - 14.7
        return self._query('gas_mu', P_psig, T_F)
    
    def gas_fvf(self, P_psia, T_F):
        """Gas FVF in ft3/scf."""
        P_psig = P_psia - 14.7
        return self._query('gas_fvf', P_psig, T_F)
    
    def solution_gor(self, P_psia, T_F):
        """Solution Gas-Oil Ratio Rs in scf/STB."""
        P_psig = P_psia - 14.7
        return self._query('gor', P_psig, T_F)
    
    def gas_fraction(self, P_psia, T_F):
        """Gas phase volume fraction (0-1)."""
        P_psig = P_psia - 14.7
        return self._query('gas_pct', P_psig, T_F) / 100.0
    
    def oil_fraction(self, P_psia, T_F):
        """Oil phase volume fraction (0-1)."""
        P_psig = P_psia - 14.7
        return self._query('oil_pct', P_psig, T_F) / 100.0
    
    def bubble_point(self, T_F):
        """Bubble point pressure in psig at given temperature."""
        # Interpolate between known bubble points
        bp_temps = np.array(sorted(self._bubble_points.keys()))
        bp_vals = np.array([self._bubble_points[t] for t in bp_temps])
        T_c = np.clip(T_F, bp_temps.min(), bp_temps.max())
        return float(np.interp(T_c, bp_temps, bp_vals))
    
    def mixture_density(self, P_psia, T_F, water_cut_frac=0.0, water_density=1020.0):
        """
        Calculate mixture density (kg/m3) at given conditions.
        Handles above/below bubble point automatically using the EOS gas fraction.
        """
        P_psig = P_psia - 14.7
        
        gas_f = self._query('gas_pct', P_psig, T_F) / 100.0
        oil_f = self._query('oil_pct', P_psig, T_F) / 100.0
        
        rho_oil = self._query('oil_rho', P_psig, T_F)
        rho_gas = self._query('gas_rho', P_psig, T_F)
        
        if np.isnan(rho_oil):
            rho_oil = 820.0  # Fallback
        if np.isnan(rho_gas):
            rho_gas = 1.0    # Fallback (very light gas at low P)
        
        # Hydrocarbon mixture density
        if gas_f + oil_f > 0:
            rho_hc = (oil_f * rho_oil + gas_f * rho_gas) / (oil_f + gas_f)
        else:
            rho_hc = rho_oil
        
        # Add water
        rho_mix = (1 - water_cut_frac) * rho_hc + water_cut_frac * water_density
        return rho_mix

    def get_temperature(self, depth_m, T_surface_F=80.0, grad_F_per_m=0.053):
        """Temperature at given depth using linear geothermal gradient."""
        return T_surface_F + grad_F_per_m * depth_m


# ======== Quick self-test ========
if __name__ == "__main__":
    pvt = PVTTable(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'PVT Export.xlsx'))
    
    print("\n" + "=" * 60)
    print("SELF-TEST: Querying properties at sample conditions")
    print("=" * 60)
    
    test_points = [
        (500, 100),
        (1000, 150),
        (1500, 200),
        (2000, 235),
        (3000, 235),
        (5000, 235),
    ]
    
    print(f"{'P(psia)':>8} {'T(F)':>6} {'rho_o':>8} {'rho_g':>8} {'mu_o':>8} {'Bo':>8} {'Rs':>8} {'Pb':>8} {'gas%':>6}")
    print("-" * 80)
    
    for P_psia, T_F in test_points:
        rho_o = pvt.oil_density(P_psia, T_F)
        rho_g = pvt.gas_density(P_psia, T_F)
        mu_o = pvt.oil_viscosity(P_psia, T_F)
        Bo = pvt.oil_fvf(P_psia, T_F)
        Rs = pvt.solution_gor(P_psia, T_F)
        Pb = pvt.bubble_point(T_F)
        gas_pct = pvt.gas_fraction(P_psia, T_F) * 100
        print(f"{P_psia:8.0f} {T_F:6.0f} {rho_o:8.1f} {rho_g:8.1f} {mu_o:8.3f} {Bo:8.4f} {Rs:8.1f} {Pb:8.1f} {gas_pct:6.1f}")
    
    print("\nBubble Point Envelope:")
    for T in pvt.temps:
        print(f"  T={T:7.1f}°F  Pb={pvt.bubble_point(T):7.1f} psig")
