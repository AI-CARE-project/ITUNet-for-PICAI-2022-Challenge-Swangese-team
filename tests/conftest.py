import importlib
import sys
import types
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def stub_module(monkeypatch, name, **attrs):
    module = types.ModuleType(name)
    for attr_name, value in attrs.items():
        setattr(module, attr_name, value)

    monkeypatch.setitem(sys.modules, name, module)

    if "." in name:
        parent_name, child_name = name.rsplit(".", 1)
        parent = sys.modules.get(parent_name)
        if parent is None:
            parent = types.ModuleType(parent_name)
            monkeypatch.setitem(sys.modules, parent_name, parent)
        setattr(parent, child_name, module)

    return module


def import_fresh(module_name):
    sys.modules.pop(module_name, None)
    return importlib.import_module(module_name)
