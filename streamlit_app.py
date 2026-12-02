"""Streamlit Cloud entry point.

The full local dashboard lives in `app/demo.py` and talks to the FastAPI
backend. Streamlit Cloud has no localhost API and should not parse the 87 MB
analysis CSV on every rerun, so the cloud entry point uses the lightweight,
self-contained QA app in `deploy/hf_space/app.py`.

Local development can use either:
    streamlit run streamlit_app.py   # lightweight, cloud-safe
    streamlit run app/demo.py        # full dashboard + API integration
"""
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parent
runpy.run_path(str(ROOT / "deploy" / "hf_space" / "app.py"), run_name="__main__")
