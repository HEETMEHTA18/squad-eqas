"""Streamlit Cloud entry point.

Streamlit Cloud expects a single script; the real application lives in
app/demo.py. Running it through runpy keeps the deployment config simple
without duplicating the whole UI.

Local development is also fine:
    streamlit run streamlit_app.py
or
    streamlit run app/demo.py
"""
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

runpy.run_path(str(ROOT / "app" / "demo.py"), run_name="__main__")
