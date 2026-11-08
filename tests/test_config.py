import os

from oattt.utils.config import apply_overrides, config_hash, load_config

ROOT = os.path.join(os.path.dirname(__file__), "..")


def test_inheritance_and_overrides():
    cfg = load_config(os.path.join(ROOT, "configs/method/m2_prefix_rescue.yaml"),
                      ["train.lr=2e-5", "seed=3", "credit.prefix_rescue.q=0.5"])
    assert cfg["llm"]["backend"] == "hf_peft"            # method overrides base
    assert cfg["env"]["name"] == "alfworld"              # from alfworld_pilot
    assert cfg["agent"]["history_k"] == 8                # from base
    assert cfg["train"]["lr"] == 2e-5 and cfg["seed"] == 3
    assert cfg["credit"]["prefix_rescue"]["q"] == 0.5
    assert cfg["credit"]["normalize"] == "tokens"        # deep merge kept base key


def test_all_method_configs_load():
    d = os.path.join(ROOT, "configs/method")
    for f in os.listdir(d):
        cfg = load_config(os.path.join(d, f))
        assert "method" in cfg and "credit" in cfg


def test_hash_stable():
    a = {"x": 1, "y": {"z": 2}}
    assert config_hash(a) == config_hash(apply_overrides(a, []))
