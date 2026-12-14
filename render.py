import argparse
from pathlib import Path
import numpy as np
from PIL import Image
from common import load_config
PALETTE = np.array([[0, 0, 0], [255, 0, 0], [0, 255, 0], [255, 255, 0], [128, 0, 128]], dtype=np.uint8)


def render(input_dir, output_dir):
    paths = sorted(Path(input_dir).glob('*.png'))
    if not paths:
        raise FileNotFoundError(f'No PNG masks in {input_dir}')
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for path in paths:
        with Image.open(path) as image:
            mask = np.asarray(image)
        if mask.ndim != 2 or not np.isin(mask, range(5)).all():
            raise ValueError(f'Invalid indexed mask: {path}')
        Image.fromarray(PALETTE[mask]).save(output_dir / path.name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/512.yaml')
    args = parser.parse_args()
    cfg = load_config(args.config)['render']
    render(cfg['input_dir'], cfg['output_dir'])
if __name__ == '__main__':
    main()
