import argparse
import json
import logging
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from build import make_model
from common import load_checkpoint, load_config, save_json
from dataset import prepare_image
from efficiency import efficiency_metrics
from metrics import MetricAccumulator
LOGGER = logging.getLogger(__name__)


def image_files(directory):
    paths = sorted((p for p in Path(directory).iterdir() if p.is_file() and p.suffix.lower() in {'.jpg',
        '.jpeg',
        '.png',
        '.bmp',
        '.webp'}))
    if not paths:
        raise RuntimeError(f'No images in {directory}')
    if len({p.stem for p in paths}) != len(paths):
        raise ValueError(f'Duplicate image stems in {directory}')
    return paths


@torch.inference_mode()
def predict_mask(model, path):
    image, original_size = prepare_image(path)
    device = next(model.parameters()).device
    pred = model(image.to(device, non_blocking=True)).argmax(1)[0]
    return (pred.cpu().numpy().astype(np.uint8), original_size)


def native_mask(pred, original_size):
    height, width = original_size
    return Image.fromarray(pred).resize((width, height), Image.Resampling.NEAREST)


def evaluate(model, images_dir, labels_dir, predictions_dir=None):
    model.eval()
    metric = MetricAccumulator()
    images = image_files(images_dir)
    if predictions_dir is not None:
        predictions_dir = Path(predictions_dir)
        predictions_dir.mkdir(parents=True, exist_ok=True)
    for index, path in enumerate(images, 1):
        pred, original_size = predict_mask(model, path)
        label_path = Path(labels_dir) / f'{path.stem}.png'
        with Image.open(label_path) as image:
            gt = np.asarray(image)
            if gt.ndim != 2 or not np.isin(gt, [0, 1, 2, 3, 4, 255]).all():
                raise ValueError(f'Invalid indexed mask: {label_path}')
            gt = np.asarray(Image.fromarray(gt.astype(np.uint8)).resize((512, 512), Image.Resampling.NEAREST))
        metric.update(pred, gt)
        if predictions_dir is not None:
            native_mask(pred, original_size).save(predictions_dir / f'{path.stem}.png')
        LOGGER.info('Evaluation %d/%d: %s', index, len(images), path.name)
    return {'metrics': metric.compute(),
        'diagnostics': metric.diagnostics(),
        'evaluation_protocol': {'input_size': 512, 'batch_size': 1, 'foreground_macro_classes': [1, 2, 3, 4], 'metrics_resolution': '512 x 512'}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/512.yaml')
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    cfg = load_config(args.config)
    model = make_model()
    load_checkpoint(cfg['evaluation']['checkpoint'], model)
    model.to(args.device)
    root = Path(cfg['data']['root']) / 'test'
    result = evaluate(model, root / 'images', root / 'labels', cfg['evaluation']['predictions_dir'])
    efficiency, protocol = efficiency_metrics(model)
    result['metrics'].update(efficiency)
    result['efficiency_protocol'] = protocol
    save_json(cfg['evaluation']['metrics_file'], result)
    print(json.dumps(result['metrics'], indent=2))
if __name__ == '__main__':
    main()
