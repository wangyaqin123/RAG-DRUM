"""方案A (RAG-DRUM) 配置加载器。

从 ``config/rag_config.yaml`` 读取配置，并以易于访问的属性形式暴露。
脚本可直接 ``python -m codes.rag_config`` 或 ``python codes/rag_config.py`` 运行。
"""
import os
import yaml

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG_PATH = os.path.join(REPO_ROOT, "config", "rag_config.yaml")


class AttrDict(dict):
    """允许以属性形式访问字典 (cfg.data.camels_path)。"""

    def __getattr__(self, name):
        try:
            value = self[name]
        except KeyError:
            raise AttributeError(name)
        if isinstance(value, dict):
            value = AttrDict(value)
            self[name] = value
        return value

    def __setattr__(self, name, value):
        self[name] = value


def _to_attrdict(obj):
    if isinstance(obj, dict):
        return AttrDict({k: _to_attrdict(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return obj
    return obj


def load_config(path=None):
    """加载 YAML 配置，返回 AttrDict。"""
    path = path or DEFAULT_CONFIG_PATH
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return _to_attrdict(raw)


if __name__ == "__main__":
    cfg = load_config()
    print("c_ret_dim =", cfg.model_a.c_ret_dim)
    print("input_dim =", cfg.model_a.input_dim)
    print("camels_path =", cfg.data.camels_path)