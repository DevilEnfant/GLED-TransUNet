from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset


class XanthocerasDataset(Dataset):

    def __init__(self, root, split):
        self.root = Path(root)
        self.split = split
        self.size = 512
        self.train = split == 'train'
        images = self.root / split / 'images'
        labels = self.root / split / 'labels'
        if not images.is_dir() or not labels.is_dir():
            raise FileNotFoundError(f'Expected {images} and {labels}')
        self.pairs = []
        seen = set()
        for p in sorted(images.iterdir()):
            if p.suffix.lower() not in ('.jpg', '.jpeg', '.png'):
                continue
            if p.stem in seen:
                raise ValueError(f'Duplicate image stem: {p.stem}')
            seen.add(p.stem)
            mask = labels / f'{p.stem}.png'
            if not mask.is_file():
                raise FileNotFoundError(f'Missing mask for {p.name}: {mask}')
            self.pairs.append((p, mask))
        if not self.pairs:
            raise RuntimeError(f'No jpg/jpeg/png images in {images}')

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        img_path, gt_path = self.pairs[index]
        with Image.open(img_path) as im:
            image = im.convert('RGB').copy()
        with Image.open(gt_path) as im:
            mask = np.asarray(im)
            if mask.ndim != 2:
                raise ValueError(f'Mask must be single-channel labels, not RGB: {gt_path}')
            if np.any(~np.isin(mask, [0, 1, 2, 3, 4, 255])):
                raise ValueError(f'Unexpected class ids in {gt_path}: {np.unique(mask)}')
            label = Image.fromarray(mask.astype('uint8'))
        original = (image.height, image.width)
        image = image.resize((self.size, self.size), resample=Image.Resampling.BICUBIC)
        label = label.resize((self.size, self.size), resample=Image.Resampling.NEAREST)
        if self.train:
            if np.random.random() < 0.5:
                image = ImageOps.mirror(image)
                label = ImageOps.mirror(label)
            if np.random.random() < 0.5:
                image = ImageOps.flip(image)
                label = ImageOps.flip(label)
            k = int(np.random.randint(0, 4))
            if k:
                image = image.rotate(90 * k, expand=False, resample=Image.Resampling.BICUBIC)
                label = label.rotate(90 * k, expand=False, resample=Image.Resampling.NEAREST)
        x = np.asarray(image, dtype=np.float32) / 255.0
        y = np.asarray(label, dtype=np.uint8).astype(np.int64)
        return {'image': torch.from_numpy(x.copy()).permute(2, 0, 1),
            'label': torch.from_numpy(y.copy()),
            'name': img_path.stem,
            'original_size': torch.tensor(original)}


def prepare_image(path):
    size = 512
    with Image.open(path) as im:
        image = im.convert('RGB').copy()
    original = (image.height, image.width)
    im = np.asarray(image.resize((size, size), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0
    return (torch.from_numpy(im.copy()).permute(2, 0, 1).unsqueeze(0), original)
