import importlib
import sys
import types
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def stub_module(monkeypatch, name, **attrs):
    module = types.ModuleType(name)
    for attr_name, value in attrs.items():
        setattr(module, attr_name, value)

    parts = name.split(".")
    for index in range(1, len(parts)):
        parent_name = ".".join(parts[:index])
        child_name = parts[index]
        parent = sys.modules.get(parent_name)
        if parent is None:
            parent = types.ModuleType(parent_name)
            monkeypatch.setitem(sys.modules, parent_name, parent)

        child_module_name = ".".join(parts[: index + 1])
        child_module = sys.modules.get(child_module_name)
        if child_module is None:
            child_module = module if child_module_name == name else types.ModuleType(child_module_name)
            monkeypatch.setitem(sys.modules, child_module_name, child_module)

        setattr(parent, child_name, child_module)

    monkeypatch.setitem(sys.modules, name, module)

    return module


def import_fresh(module_name):
    sys.modules.pop(module_name, None)
    return importlib.import_module(module_name)
