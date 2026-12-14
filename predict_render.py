import argparse
from pathlib import Path
import numpy as np
from PIL import Image
from build import make_model
from common import load_checkpoint, load_config
from evaluation import image_files, native_mask, predict_mask
from render import PALETTE


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/512.yaml')
    parser.add_argument('--checkpoint')
    parser.add_argument('--input-dir', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    cfg = load_config(args.config)
    model = make_model()
    load_checkpoint(args.checkpoint or cfg['evaluation']['checkpoint'], model)
    model.to(args.device).eval()
    output = Path(args.output_dir)
    masks = output / 'masks'
    overlays = output / 'overlays'
    masks.mkdir(parents=True, exist_ok=True)
    overlays.mkdir(parents=True, exist_ok=True)
    for path in image_files(args.input_dir):
        pred, original_size = predict_mask(model, path)
        mask = native_mask(pred, original_size)
        name = f'{path.stem}.png'
        mask.save(masks / name)
        with Image.open(path) as image:
            original = image.convert('RGB')
        colored = Image.fromarray(PALETTE[np.asarray(mask)])
        Image.blend(original, colored, 0.5).save(overlays / name)
        print(name)
if __name__ == '__main__':
    main()
