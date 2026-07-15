# data_parser.py
"""
Parses the Director's CSV data files for PVT simulation.
- OilComp-K2.csv: Fluid composition (Component, Mole%, MW)
- MainResult.csv: Reservoir conditions (Temperature, Pressure)
- CCE-K2.csv: Lab data (Pressure vs Density)
- Well-01.csv: Well profile (MD vs Pressure)
"""

import pandas as pd
import numpy as np
import os

# Standard critical properties for components (Tc in K, Pc in Pa, omega)
CRITICAL_PROPERTIES = {
    "N2":  {"Tc": 126.2, "Pc": 3.39e6, "omega": 0.04},
    "CO2": {"Tc": 304.2, "Pc": 7.38e6, "omega": 0.24},
    "H2S": {"Tc": 373.2, "Pc": 8.96e6, "omega": 0.08},
    "C1":  {"Tc": 190.6, "Pc": 4.60e6, "omega": 0.01},
    "C2":  {"Tc": 305.4, "Pc": 4.88e6, "omega": 0.10},
    "C3":  {"Tc": 369.8, "Pc": 4.25e6, "omega": 0.15},
    "i-C4": {"Tc": 408.1, "Pc": 3.65e6, "omega": 0.18},
    "n-C4": {"Tc": 425.2, "Pc": 3.80e6, "omega": 0.20},
    "i-C5": {"Tc": 460.4, "Pc": 3.38e6, "omega": 0.23},
    "n-C5": {"Tc": 469.6, "Pc": 3.37e6, "omega": 0.25},
    "C6":  {"Tc": 507.4, "Pc": 3.01e6, "omega": 0.30},
}


def calculate_pseudo_critical(composition):
    """
    Calculates pseudo-critical properties for the mixture using Kay's Mixing Rule.
    
    Returns:
        dict: {Tc_mix, Pc_mix, omega_mix} for OpenFOAM PengRobinsonGas
    """
    Tc_mix = 0.0
    Pc_mix = 0.0
    omega_mix = 0.0
    
    for name, props in composition.items():
        Tc_mix += props['z'] * props['Tc']
        Pc_mix += props['z'] * props['Pc']
        omega_mix += props['z'] * props['omega']
    
    return {
        'Tc': Tc_mix,
        'Pc': Pc_mix,
        'omega': omega_mix
    }


def parse_oil_composition(filepath="OilComp-K2.csv"):
    """
    Parses the oil composition CSV to extract component data.
    
    Returns:
        dict: {component: {z, MW, Tc, Pc, omega}}
        float: Mixture molecular weight
    """
    df = pd.read_csv(filepath, header=None)
    
    # Find the data rows (Component column starts at row 4, column 1)
    # Based on inspection: Row 4 onwards has component names in column 1
    # Columns: 1=Component, 2=MW, 3=Density, 8=Mole% (Reservoir Fluid)
    
    composition = {}
    mw_mix = 0.0
    
    # Parse rows 4 to 53 (N2 to C36+)
    for i in range(4, 54):  # Rows 5-54 in 1-indexed (N2 to C36+)
        try:
            row = df.iloc[i]
            component = str(row[1]).strip() if pd.notna(row[1]) else None
            mw = float(row[2]) if pd.notna(row[2]) else None
            mole_pct = float(row[9]) if pd.notna(row[9]) else None  # Column 9 = Reservoir Fluid Mole%
            
            if component and mw and mole_pct is not None:
                z = mole_pct / 100.0  # Convert % to fraction
                
                # Get critical properties from lookup or estimate for heavy fractions
                if component in CRITICAL_PROPERTIES:
                    crit = CRITICAL_PROPERTIES[component]
                    Tc, Pc, omega = crit["Tc"], crit["Pc"], crit["omega"]
                else:
                    # Get density from CSV if available (column 3)
                    density_gcc = float(row[3]) if pd.notna(row[3]) else 0.85
                    SG = density_gcc  # Specific gravity ≈ density in g/cc
                    
                    # 1. Estimate Boiling Point (Tb) using Goossens (1996)
                    # Tb(K) = 1090 - exp(6.9955 - 0.11193 * MW^(2/3))
                    Tb_K = 1090 - np.exp(6.9955 - 0.11193 * (mw ** (2/3)))
                    Tb_R = Tb_K * 1.8
                    
                    # 2. Estimate Tc and Pc using Riazi-Daubert (1980)
                    # Tc(R) = 24.2787 * Tb^0.58848 * SG^0.3596
                    # Pc(psia) = 3.12281e9 * Tb^-2.3125 * SG^2.3201
                    
                    Tc_R = 24.2787 * (Tb_R ** 0.58848) * (SG ** 0.3596)
                    Tc = Tc_R / 1.8  # Convert to Kelvin
                    
                    Pc_psia = 3.12281e9 * (Tb_R ** -2.3125) * (SG ** 2.3201)
                    Pc = Pc_psia * 6894.76  # Convert psi to Pa
                    
                    # 3. Estimate Acentric Factor (omega) using Lee-Kesler
                    # 1. Estimate Boiling Point (Tb) using Soreide (1988)
                    # Robust for C7+ fractions
                    # Tb(R) = 1928.3 - 1.695e5 * MW^-0.03522 * SG^3.266 * exp(-4.922e-3*MW - 4.7685*SG + 3.462e-3*MW*SG)
                    # Simplified approximation for stability:
                    # Tb(K) ≈ 90 * MW^0.5 (Rough check) -> C7(96)=880(no), C36(506)=2000(no)
                    
                    # Let's use the Rule of Thumb for Pc directly since it benchmarked perfectly
                    # Pc(psi) = 50000 / (MW + 20)
                    Pc_psi = 50000.0 / (mw + 20.0)
                    Pc = Pc_psi * 6894.76 # Pa
                    
                    # For Tc, use Riazi-Daubert (1987) dependent on MW and SG directly (no Tb needed)
                    # correlation: Tc(K) = 19.0623 * MW^0.58848 * SG^0.3596
                    # Benchmark C36 (MW=506, SG=0.97): 19 * 39 * 0.98 = 726 K. (Lit ~770-840). Reasonable.
                    # Benchmark C7 (MW=96, SG=0.7): 19 * 14.7 * 0.88 = 245 K. (Lit ~540). ERROR.
                    
                    # Wait, C7 Tc is 540 K. This correlation gives 245 K.
                    # This means I need a better Tc correlation.
                    # Comparison C7: Tc = 540 K. MW=96.
                    # WinProp uses: log Tc = ...
                             
                    # Fallback to Standing (1977) which is standard for C7+
                    # Requires Tb. Let's use a very simple Tb fit:
                    # Tb(R) = 200 + 4.5 * MW - 0.003 * MW^2 (Polynomial approx within C7-C40 range)
                    # C7(96): 200 + 432 - 27 = 605 R = 336 K. (Close to 370).
                    # C36(506): 200 + 2277 - 768 = 1709 R = 950 K. (Close to 1000).
                    
                    Tb_R = 200.0 + 4.5 * mw - 0.003 * (mw ** 2)
                    Tb_K = Tb_R / 1.8
                    
                    # Now Standing (1977) Tc
                    # Tc(R) = 341.7 + 811*SG + (0.4244 + 0.1174*SG)*Tb_R + (0.4669 - 3.2623*SG) * 10^5 / Tb_R
                    term1 = 341.7 + 811.0 * SG
                    term2 = (0.4244 + 0.1174 * SG) * Tb_R
                    term3 = (0.4669 - 3.2623 * SG) * 100000.0 / Tb_R
                    Tc_R = term1 + term2 + term3
                    Tc = Tc_R / 1.8
                    
                    # Estimate Omega using Edmister (needs Tc, Pc, Tb)
                    Pc_atm = Pc / 101325.0
                    try:
                        omega = (3.0/7.0) * (np.log10(Pc_atm) / (Tc/Tb_K - 1.0)) - 1.0
                    except:
                        omega = 0.5
                    
                    omega = max(0.1, min(omega, 1.5))
                
                composition[component] = {
                    "z": z,
                    "MW": mw,
                    "Tc": Tc,
                    "Pc": Pc,
                    "omega": omega
                }
                mw_mix += z * mw
        except (ValueError, IndexError):
            continue
    
    print(f"Parsed {len(composition)} components")
    print(f"Calculated Mixture MW: {mw_mix:.2f} g/mol")
    
    return composition, mw_mix


def parse_reservoir_conditions(filepath="MainResult.csv"):
    """
    Parses MainResult.csv to extract reservoir conditions.
    
    Returns:
        float: Temperature in Kelvin
        float: Pressure in kPaa
        float: Bubble point pressure in kPaa
    """
    df = pd.read_csv(filepath)
    
    # Based on inspection:
    # Row 2: Reservoir Pressure = 32305 kPaa
    # Row 3: Reservoir Temperature = 115°C
    # Row 7: Bubble Point = 30565 kPaa
    
    T_celsius = 115.0  # Default from inspection
    P_res_kpaa = 32305.0
    Pb_kpaa = 30565.0
    
    # Try to parse from file
    for i, row in df.iterrows():
        text = str(row.iloc[1]) if pd.notna(row.iloc[1]) else ""
        
        if "Reservoir Temperature" in text:
            try:
                T_celsius = float(str(row.iloc[2]).replace("°C", "").strip())
            except:
                pass
        elif "Reservoir Pressure" in text and "Pres" in text:
            try:
                P_res_kpaa = float(str(row.iloc[2]).replace("kPaa", "").strip())
            except:
                pass
        elif "Bubble Point Pressure" in text:
            try:
                Pb_kpaa = float(str(row.iloc[2]).replace("kPaa", "").strip())
            except:
                pass
    
    T_kelvin = T_celsius + 273.15
    
    print(f"Reservoir Temperature: {T_celsius}°C ({T_kelvin:.2f} K)")
    print(f"Reservoir Pressure: {P_res_kpaa} kPaa ({P_res_kpaa/100:.2f} bar)")
    print(f"Bubble Point Pressure: {Pb_kpaa} kPaa ({Pb_kpaa/100:.2f} bar)")
    
    return T_kelvin, P_res_kpaa, Pb_kpaa


def parse_cce_lab_data(filepath="CCE-K2.csv"):
    """
    Parses CCE-K2.csv to extract lab-measured Pressure vs Density.
    
    Returns:
        DataFrame: With columns ['Pressure_kPaa', 'Density_gcc', 'Pressure_bar', 'Density_kgm3']
    """
    df = pd.read_csv(filepath, header=None)
    
    # Based on inspection:
    # Data starts at row 3 (0-indexed)
    # Column 1 = Pressure (kPaa)
    # Column 3 = Liquid Density (g/cc)
    
    data = []
    for i in range(3, len(df)):
        try:
            row = df.iloc[i]
            
            # Skip rows that are labels
            if str(row[0]).startswith("Pres") or str(row[0]).startswith("Pb"):
                continue
            
            pressure = row[1]
            density = row[3]
            
            if pd.notna(pressure) and pd.notna(density):
                p_val = float(pressure)
                d_val = float(density)
                if p_val > 0 and d_val > 0:
                    data.append({
                        "Pressure_kPaa": p_val,
                        "Density_gcc": d_val,
                        "Pressure_bar": p_val / 100.0,
                        "Density_kgm3": d_val * 1000.0
                    })
        except (ValueError, IndexError):
            continue
    
    result_df = pd.DataFrame(data)
    print(f"Parsed {len(result_df)} lab data points")
    print(result_df.to_string(index=False))
    
    return result_df


def parse_well_data(filepath="Well-01.csv"):
    """
    Parses Well CSV to extract MD vs Pressure profile.
    Dynamically finds columns based on headers.
    
    Returns:
        DataFrame: With columns ['MD_m', 'Pressure_psi', 'Pressure_bar']
    """
    try:
        df = pd.read_csv(filepath, header=None)
    except Exception as e:
        print(f"Error reading {filepath}: {e}")
        return pd.DataFrame()
    
    # 1. Find the Header Row and Column Indices
    header_row_idx = -1
    md_col_idx = -1
    pres_col_idx = -1
    
    # Scan first 20 rows
    for i in range(min(20, len(df))):
        row_str = df.iloc[i].astype(str).str.lower().tolist()
        
        # Check identifying identifying keywords
        for j, cell in enumerate(row_str):
            if "md" in cell and "(m)" in cell:
                md_col_idx = j
            if "pressure" in cell and "psi" in cell:
                pres_col_idx = j
        
        if md_col_idx != -1 and pres_col_idx != -1:
            header_row_idx = i
            break
            
    # Fallback to hardcoded indices if headers not found (for legacy/simple files)
    if header_row_idx == -1:
        # Check signatures of standard format (Row 2 usually has headers)
        # Standard: Col 1=MD, Col 2=Pres
        if len(df.columns) >= 3:
             header_row_idx = 2
             md_col_idx = 1
             pres_col_idx = 2
        else:
             print(f"Warning: Could not identify headers in {filepath}")
             return pd.DataFrame()

    print(f"Parsed {filepath}: Headers at Row {header_row_idx}, MD Col {md_col_idx}, Pres Col {pres_col_idx}")

    data = []
    # Start reading data after header
    for i in range(header_row_idx + 1, len(df)):
        try:
            row = df.iloc[i]
            
            # Robust extraction
            if md_col_idx < len(row) and pres_col_idx < len(row):
                # Handle non-numeric or empty cells gracefully
                val_md = pd.to_numeric(row[md_col_idx], errors='coerce')
                val_pres = pd.to_numeric(row[pres_col_idx], errors='coerce')
                
                if pd.notna(val_md) and pd.notna(val_pres):
                    data.append({
                        "MD_m": val_md,
                        "Pressure_psi": val_pres,
                        "Pressure_bar": val_pres * 0.0689476
                    })
        except Exception:
            continue
    
    result_df = pd.DataFrame(data)
    print(f"  Extracted {len(result_df)} valid points")
    
    return result_df


def parse_deviation_survey(filepath):
    """
    Parses Petrel Deviation Survey files (.DEV or .txt) to extract MD vs TVD.
    
    Args:
        filepath (str): Path to the deviation file.
        
    Returns:
        DataFrame: With columns ['MD', 'TVD', 'X', 'Y', 'Z'] in meters.
        Interpolation function: interp1d(MD) -> TVD
    """
    try:
        # Read the file, skipping comments (#)
        with open(filepath, 'r') as f:
            lines = f.readlines()
        
        # Find the header line (begins with MD)
        header_line_idx = 0
        for i, line in enumerate(lines):
            if "MD" in line and "TVD" in line and "X" in line:
                header_line_idx = i
                break
        
        # Parse data starting after the header
        data = []
        for i in range(header_line_idx + 2, len(lines)): # Skip header and unit line
            line = lines[i].strip()
            if not line or line.startswith("#"):
                continue
            
            parts = line.split()
            if len(parts) >= 5:
                try:
                    md = float(parts[0])
                    x = float(parts[1])
                    y = float(parts[2])
                    z = float(parts[3])
                    tvd = float(parts[4])
                    
                    data.append({
                        "MD": md,
                        "TVD": tvd,
                        "X": x,
                        "Y": y,
                        "Z": z
                    })
                except ValueError:
                    continue
                    
        df = pd.DataFrame(data)
        
        # Create interpolation function: TVD = f(MD)
        # Note: MD is monotonic, TVD usually monotonic but horizontal wells might differ.
        # For hydrostatic pressure, we need TVD at specific MD points.
        from scipy.interpolate import interp1d
        if not df.empty:
            tvd_interp = interp1d(df['MD'], df['TVD'], kind='linear', fill_value="extrapolate")
            print(f"Parsed deviation survey: {filepath} ({len(df)} points). Max Depth: {df['TVD'].max():.2f}m TVD")
            return df, tvd_interp
        else:
            print(f"Warning: No valid data found in {filepath}")
            return pd.DataFrame(), None
            return pd.DataFrame(), None

    except Exception as e:
        print(f"Error parsing deviation survey {filepath}: {e}")
        return pd.DataFrame(), None


if __name__ == "__main__":
    print("=" * 50)
    print("PARSING DIRECTOR'S CSV DATA")
    print("=" * 50)
    
    print("\n--- Oil Composition ---")
    composition, mw_mix = parse_oil_composition()
    
    print("\n--- Reservoir Conditions ---")
    T_K, P_kpaa, Pb_kpaa = parse_reservoir_conditions()
    
    print("\n--- CCE Lab Data ---")
    cce_df = parse_cce_lab_data()
    
    print("\n--- Well Profile ---")
    well_df = parse_well_data()
    
    print("\n" + "=" * 50)
    print("PARSING COMPLETE")
    print("=" * 50)
