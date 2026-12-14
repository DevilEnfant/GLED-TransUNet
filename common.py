import json
import random
from pathlib import Path
import numpy as np
import torch
import yaml


def load_config(path):
    with open(path, encoding='utf-8') as f:
        return yaml.safe_load(f)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_checkpoint(path, model):
    obj = torch.load(path, map_location='cpu', weights_only=True)
    state = obj.get('model', obj.get('state_dict', obj))
    state = {k.removeprefix('module.'): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    return obj


def save_json(path, data):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
