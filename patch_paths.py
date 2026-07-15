import os
import glob

# For all .py files in scripts/ and app.py
files = glob.glob('scripts/*.py') + ['app.py']

replacements = [
    # sys.path
    (r"sys.path.insert(0, 'd:/PVT/director_ui')", r"sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))"),
    (r"sys.path.insert(0, 'd:/PVT')", r"sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))"),
    
    # PVT Excel
    (r"r'd:\PVT\PVT Export.xlsx'", r"os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'PVT Export.xlsx')"),
    (r'r"d:\PVT\PVT Export.xlsx"', r"os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'PVT Export.xlsx')"),
    
    # DEV and CSV files
    (r"os.path.join('d:/PVT', f'{well_name}.DEV')", r"os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', f'{well_name}.DEV')"),
    (r"os.path.join('d:/PVT', f'{well_name}.Dev')", r"os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', f'{well_name}.Dev')"),
    (r"os.path.join('d:/PVT', f'{well_name}.csv')", r"os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', f'{well_name}.csv')"),
    
    (r"os.path.join('d:/PVT', f'{well}.DEV')", r"os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', f'{well}.DEV')"),
    (r"os.path.join('d:/PVT', f'{well}.Dev')", r"os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', f'{well}.Dev')"),
    (r"os.path.join('d:/PVT', f'{well}.csv')", r"os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', f'{well}.csv')"),
    
    # Outputs (Images, Dataframes, Weights) (place them in hf_deployment root)
    (r"OUT_DIR = r'd:\PVT\director_ui'", r"OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')"),
    (r'out_dir = r"d:\PVT\director_ui"', r'out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")'),
    (r'OUT_DIR = r"d:\PVT\director_ui"', r'OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")'),
    
    (r'r"d:\PVT\director_ui\PINN_Training_Data.csv"', r"os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'PINN_Training_Data.csv')"),
    (r'r"d:\PVT\director_ui\PINN_Weights_v1.pth"', r"os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'PINN_Weights_v1.pth')"),
    (r'r"d:\PVT\director_ui\PINN_Loss_History.csv"', r"os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'PINN_Loss_History.csv')"),
    
    (r'rf"d:\PVT\director_ui\PINN_Val_{w}.png"', r"os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', f'PINN_Val_{w}.png')"),
    
    # FastAPI specific (app.py) adjustments
    (r'cwd=r"d:\PVT\director_ui"', r'cwd=os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts")'),
]

for fpath in files:
    if not os.path.exists(fpath): continue
    with open(fpath, 'r', encoding='utf-8') as f:
        content = f.read()
    
    orig = content
    for old, new in replacements:
        content = content.replace(old, new)
        
    if content != orig:
        with open(fpath, 'w', encoding='utf-8') as f:
            f.write(content)
        print(f"Patched {fpath}")

print("Done patching.")
