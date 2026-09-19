"""Config loading. BUGFIX: configs/config.yaml and configs/full_6g.yaml shipped with
the project but no script read either file, so editing them had no effect whatsoever.
They are now the source of defaults; CLI flags override them.
"""
from pathlib import Path
import yaml

ROOT=Path(__file__).resolve().parents[1]

def load(name='config.yaml'):
    p=ROOT/'configs'/name
    if not p.exists(): raise FileNotFoundError(p)
    return yaml.safe_load(p.read_text()) or {}

def get(section=None,name='config.yaml',default=None):
    c=load(name)
    return c if section is None else c.get(section,default if default is not None else {})
