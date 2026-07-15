# PINN Wellbore Simulation Dashboard

A complete, end-to-end framework applying **Physics-Informed Neural Networks (PINN)** to wellbore transient and steady-state simulations, replacing expensive numerical integration with sub-millisecond AI inference.

## Project Structure
- `app.py`: High-performance FastAPI backend to orchestrate the simulation data and models.
- `scripts/`: Upgraded deviation-aware RK4 and Lax-Friedrichs Python solvers for multiphase flow.
- `data/`: Real-world field measurements, deviated well surveys, and compositional PVT property tables.
- `frontend/`: A premium, glassmorphic UI visualizing pressure profiles, multiphase evolution, and model efficacy.

## How to Run (Local)
1. Ensure Python 3.9+ is installed.
2. Run `pip install -r requirements.txt`.
3. Start the UI Server: `python -m uvicorn app:app --host 0.0.0.0 --port 7860`
4. Access globally on `localhost:7860/frontend/index.html`

## Cloud Deployment (Hugging Face / Render)
This package is fully configured for 1-click **Docker** deployment on Hugging Face Spaces or Render Web Services. The provided `Dockerfile` binds automatically to Port 7860 and handles PyTorch environmental constraints out-of-the-box.
