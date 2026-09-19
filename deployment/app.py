"""Legacy entry point. The dashboard now lives in dashboard/app.py (15 pages, modular
backend). This shim keeps the previously documented command working so there is only
ONE dashboard implementation to maintain.

    streamlit run dashboard/app.py      <- preferred
    streamlit run deployment/app.py     <- still works, delegates here
"""
import sys, pathlib, runpy
ROOT=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'src'))
runpy.run_path(str(ROOT/'dashboard'/'app.py'),run_name='__main__')
