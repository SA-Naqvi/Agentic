from __future__ import annotations


def make_env(cfg: dict):
    name = cfg["env"]["name"]
    if name == "alfworld":
        from oattt.envs.alfworld_env import AlfworldEnv
        return AlfworldEnv(cfg)
    if name == "webshop":
        from oattt.envs.webshop_env import WebShopEnv
        return WebShopEnv(cfg)
    raise ValueError(name)
