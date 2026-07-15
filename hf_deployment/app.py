import os
import json
import asyncio
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Optional
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="PINN Pipeline API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static mounts
app.mount("/frontend", StaticFiles(directory="frontend", html=True), name="frontend")
app.mount("/images", StaticFiles(directory="."), name="images")

class PipelineConfig(BaseModel):
    tubing_id_inch: float
    thp_psi: Optional[float] = None
    gor: Optional[float] = None
    wc: Optional[float] = None
    wells: list[str] = ["Well-01", "Well-02", "Well-03", "Well-04", "Well-05"]

@app.post("/api/run")
async def run_pipeline(config: PipelineConfig):
    # Base dictionary from original script
    base_wells = {
        "Well-01": {"rate_blpd": 1000, "tubing_id_inch": 2.441, "depth_m": 2900, "thp_psi": 150, "wc": 40, "gor": 200},
        "Well-02": {"rate_blpd": 1372, "tubing_id_inch": 2.441, "depth_m": 2913, "thp_psi": 155, "wc": 37, "gor": 212},
        "Well-03": {"rate_blpd": 947,  "tubing_id_inch": 2.441, "depth_m": 3401, "thp_psi": 153, "wc": 43, "gor": 198},
        "Well-04": {"rate_blpd": 1650, "tubing_id_inch": 2.99,  "depth_m": 2871, "thp_psi": 143, "wc": 55, "gor": 175},
        "Well-05": {"rate_blpd": 1540, "tubing_id_inch": 2.99,  "depth_m": 2808, "thp_psi": 160, "wc": 35, "gor": 205}
    }
    
    custom_wells = {}
    for w in config.wells:
        if w in base_wells:
            w_data = base_wells[w].copy()
            w_data["tubing_id_inch"] = config.tubing_id_inch
            
            if config.thp_psi is not None:
                w_data["thp_psi"] = config.thp_psi
            if config.gor is not None:
                w_data["gor"] = config.gor
            if config.wc is not None:
                w_data["wc"] = config.wc
                
            custom_wells[w] = w_data
            
    env = os.environ.copy()
    env["WELLS_PARAMS"] = json.dumps(custom_wells)
    env["PYTHONUNBUFFERED"] = "1"
    
    async def log_generator():
        scripts = ["data_prep_nn.py", "train_pinn.py", "validate_pinn.py"]
        
        for script in scripts:
            yield f"\n>>>> STARTING {script} <<<<\n".encode("utf-8")
            
            process = await asyncio.create_subprocess_exec(
                "python", script,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                cwd=os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts"),
                env=env
            )
            
            while True:
                line = await process.stdout.readline()
                if not line:
                    break
                yield line
                
            await process.wait()
            if process.returncode != 0:
                yield f"\n>>>> ERROR IN {script} | EXIT CODE: {process.returncode} <<<<\n".encode("utf-8")
                break
            else:
                yield f"\n>>>> COMPLETED {script} <<<<\n".encode("utf-8")
                
        yield b"\n==== PIPELINE FULLY COMPLETED ====\n"
                
    return StreamingResponse(log_generator(), media_type="text/plain")

@app.get("/api/results")
async def get_results():
    # Return paths to the generated validation PNGs so the frontend can load them
    # Ensure cache busting by appending a timestamp
    import time
    ts = int(time.time())
    images = [f"/images/PINN_Val_Well-0{i}.png?t={ts}" for i in range(1, 6)]
    return {"images": images}

if __name__ == "__main__":
    import uvicorn
    # Make sure to run in director_ui directory
    uvicorn.run(app, host="0.0.0.0", port=8000)
