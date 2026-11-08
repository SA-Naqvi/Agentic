"""Credit modules (and anything the method uses) must never read the oracle (plan §7)."""
import ast
import os

PKG = os.path.join(os.path.dirname(__file__), "..", "oattt")
METHOD_PKGS = ["credit", "teacher", "train", "agent", "llm", "envs", "data"]


def imports_of(path):
    tree = ast.parse(open(path, encoding="utf-8").read())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                yield a.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            yield node.module


def test_no_oracle_imports_in_method_code():
    bad = []
    for sub in METHOD_PKGS:
        for root, _, files in os.walk(os.path.join(PKG, sub)):
            for f in files:
                if f.endswith(".py"):
                    p = os.path.join(root, f)
                    bad += [(p, m) for m in imports_of(p) if "oracle" in m]
    assert not bad, f"oracle imported by method code: {bad}"


def test_method_env_never_requests_expert():
    src = open(os.path.join(PKG, "envs", "alfworld_env.py"), encoding="utf-8").read()
    assert "make_tw_env(task.path, with_expert=False)" in src
