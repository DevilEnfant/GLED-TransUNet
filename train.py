import argparse
import contextlib
import csv
import logging
import math
import os
import sys
import time
from datetime import timedelta
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from build import make_model
from common import load_checkpoint, load_config, save_json, seed_all
from dataset import XanthocerasDataset
from evaluation import evaluate
from losses import SegmentationCriterion


def train_epoch(model, loader, optimizer, criterion, device, accum, step, total_steps, cfg):
    model.train()
    sums = torch.zeros(4, device=device)
    optimizer.zero_grad(set_to_none=True)
    for i, batch in enumerate(loader):
        start = i // accum * accum
        group_size = min(accum, len(loader) - start)
        sync = i - start + 1 == group_size
        guard = model.no_sync() if isinstance(model, DDP) and (not sync) else contextlib.nullcontext()
        with guard:
            images = batch['image'].to(device, non_blocking=True)
            labels = batch['label'].to(device, non_blocking=True)
            loss, ce, dice = criterion(model(images), labels)
            (loss / group_size).backward()
        count = images.shape[0]
        sums[:3] += torch.stack((loss.detach(), ce.detach(), dice.detach())) * count
        sums[3] += count
        if sync:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            lr = cfg['lr'] * max(0.0, 1 - step / total_steps) ** cfg['poly_power']
            for group in optimizer.param_groups:
                group['lr'] = lr
    if dist.is_initialized():
        dist.all_reduce(sums)
    return ((sums[:3] / sums[3].clamp(min=1)).tolist(), step)


def run(cfg):
    world = int(os.environ.get('WORLD_SIZE', 1))
    rank = int(os.environ.get('RANK', 0))
    local = int(os.environ.get('LOCAL_RANK', 0))
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for training')
    torch.cuda.set_device(local)
    device = torch.device('cuda', local)
    if world > 1:
        dist.init_process_group('nccl', timeout=timedelta(minutes=60))
    try:
        fit(cfg, world, rank, local, device)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def fit(cfg, world, rank, local, device):
    train_cfg = cfg['training']
    data_cfg = cfg['data']
    main = rank == 0
    seed_all(cfg['seed'] + rank)
    save_dir = Path(train_cfg['save_dir'])
    logger = logging.getLogger('train')
    if main:
        save_dir.mkdir(parents=True, exist_ok=True)
        logging.basicConfig(level=logging.INFO,
            format='%(asctime)s %(message)s',
            handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(save_dir / 'train.log')])
        save_json(save_dir / 'effective_config.json', cfg)
    dataset = XanthocerasDataset(data_cfg['root'], 'train')
    sampler = DistributedSampler(dataset, shuffle=True, seed=cfg['seed']) if world > 1 else None
    micro = int(train_cfg['micro_batch_per_gpu'])
    global_batch = int(train_cfg['global_batch_size'])
    if micro <= 0 or global_batch <= 0 or global_batch % (world * micro):
        raise ValueError('global_batch_size must be a positive multiple of world_size * micro_batch_per_gpu')
    accum = global_batch // (world * micro)
    workers = data_cfg['num_workers']
    loader = DataLoader(dataset,
        batch_size=micro,
        sampler=sampler,
        shuffle=sampler is None,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0)
    model = make_model().to(device)
    criterion = SegmentationCriterion()
    optimizer = torch.optim.SGD(model.parameters(),
        lr=train_cfg['lr'],
        momentum=train_cfg['momentum'],
        weight_decay=train_cfg['weight_decay'])
    epochs = int(train_cfg['epochs'])
    total_steps = epochs * math.ceil(len(loader) / accum)
    start_epoch, step, best = (1, 0, float('-inf'))
    resume = train_cfg['resume']
    if resume:
        checkpoint = load_checkpoint(resume, model)
        old_loss = checkpoint.get('config', {}).get('loss', {})
        if old_loss.get('type', 'ce') != 'ce':
            raise ValueError('Only CE + Dice training can be resumed; other full-model weights are valid for inference')
        optimizer.load_state_dict(checkpoint['optimizer'])
        start_epoch = int(checkpoint['epoch']) + 1
        step = int(checkpoint['global_step'])
        best = float(checkpoint.get('best_mIoU', best))
        old_data = checkpoint.get('config', {}).get('data', {})
        if old_data.get('eval_split', 'val') != 'val':
            best = float('-inf')
    else:
        pretrained = cfg['model']['pretrained_npz']
        with np.load(pretrained, allow_pickle=False) as weights:
            model.load_from(weights)
    if world > 1:
        model = DDP(model, device_ids=[local], output_device=local, find_unused_parameters=True)
    raw = model.module if world > 1 else model
    history = save_dir / 'history.csv'
    if main:
        logger.info('GPUs=%d global_batch=%d micro_batch=%d accumulation=%d', world, global_batch, micro, accum)
        if start_epoch == 1 or not history.exists():
            with history.open('w', newline='') as f:
                csv.writer(f).writerow(['epoch', 'loss', 'ce', 'dice', 'lr', 'mIoU', 'mDice', 'seconds'])
    for epoch in range(start_epoch, epochs + 1):
        if sampler is not None:
            sampler.set_epoch(epoch)
        started = time.perf_counter()
        averages, step = train_epoch(model, loader, optimizer, criterion, device, accum, step, total_steps, train_cfg)
        if world > 1:
            dist.barrier()
        if main:
            scores = {}
            improved = False
            if epoch % train_cfg['eval_interval'] == 0 or epoch == epochs:
                root = Path(data_cfg['root']) / 'val'
                result = evaluate(raw, root / 'images', root / 'labels')
                save_json(save_dir / f'epoch_{epoch:03d}_metrics.json', result)
                scores = result['metrics']
                if scores['mIoU'] is not None and scores['mIoU'] > best:
                    best = scores['mIoU']
                    improved = True
            state = {'model': raw.state_dict(),
                'optimizer': optimizer.state_dict(),
                'epoch': epoch,
                'global_step': step,
                'best_mIoU': best,
                'config': cfg}
            if improved:
                torch.save(state, save_dir / 'best.pth')
            if epoch % train_cfg['save_interval'] == 0 or epoch == epochs:
                torch.save(state, save_dir / f'epoch_{epoch:03d}.pth')
                torch.save(state, save_dir / 'latest.pth')
            lr = optimizer.param_groups[0]['lr']
            elapsed = time.perf_counter() - started
            logger.info('Epoch %d/%d loss=%.5f CE=%.5f Dice=%.5f lr=%.8f mIoU=%s mDice=%s',
                epoch,
                epochs,
                *averages,
                lr,
                scores.get('mIoU'),
                scores.get('mDice'))
            with history.open('a', newline='') as f:
                csv.writer(f).writerow([epoch, *averages, lr, scores.get('mIoU'), scores.get('mDice'), elapsed])
        if world > 1:
            dist.barrier()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/512.yaml')
    args = parser.parse_args()
    run(load_config(args.config))
if __name__ == '__main__':
    main()
