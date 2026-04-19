"""Config loader — reads YAML files into dicts."""
import yaml
from pathlib import Path
from typing import Dict, Any

def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f)

def load_all_configs(config_dir: str = "configs") -> Dict[str, Any]:
    configs = {}
    for yaml_file in Path(config_dir).glob("*.yaml"):
        configs[yaml_file.stem] = load_config(str(yaml_file))
    return configs
