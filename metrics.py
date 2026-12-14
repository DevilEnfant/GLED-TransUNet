import numpy as np
from skimage.morphology import skeletonize
NAMES = ('T', 'SB', 'FLB', 'SLB')
STAGES = ('T_SB', 'T_SB_FLB', 'T_SB_FLB_SLB')


def cm_update(gt, pred):
    if gt.shape != pred.shape:
        raise ValueError(f'Shape mismatch: {gt.shape} vs {pred.shape}')
    valid = gt != 255
    g = gt[valid].astype('int64')
    p = pred[valid].astype('int64')
    if np.any((g < 0) | (g > 4)) or np.any((p < 0) | (p > 4)):
        raise ValueError('Class indices outside 0-4')
    return np.bincount(5 * g + p, minlength=25).reshape(5, 5)


def pixel_results(cm):
    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0).astype(float) - tp
    fn = cm.sum(axis=1).astype(float) - tp
    out = {}
    for name, numer, denom in (('P', tp, tp + fp),
        ('R', tp, tp + fn),
        ('Dice', 2 * tp, 2 * tp + fp + fn),
        ('IoU', tp, tp + fp + fn)):
        out[name] = np.divide(numer, denom, out=np.zeros(5, dtype=float), where=denom > 0) * 100
    return out


class MetricAccumulator:

    def __init__(self):
        self.cm = np.zeros((5, 5), dtype=np.int64)
        self.stage_cm = {k: np.zeros((5, 5), dtype=np.int64) for k in STAGES}
        self.stage_n = {k: 0 for k in STAGES}
        self.stage_unknown = 0
        self.images = 0
        self.sk = np.zeros((4, 4), dtype=np.int64)

    def update(self, pred, gt):
        pred = np.asarray(pred)
        gt = np.asarray(gt)
        c = cm_update(gt, pred)
        self.cm += c
        self.images += 1
        valid = gt != 255
        present = set(np.unique(gt[valid]).tolist()) - {0}
        if 4 in present:
            stage = STAGES[2]
        elif 3 in present:
            stage = STAGES[1]
        elif 1 in present or 2 in present:
            stage = STAGES[0]
        else:
            stage = None
        if stage is None:
            self.stage_unknown += 1
        else:
            self.stage_cm[stage] += c
            self.stage_n[stage] += 1
        for cls in (1, 2, 3, 4):
            g = (gt == cls) & valid
            p = (pred == cls) & valid
            gs = skeletonize(g)
            ps = skeletonize(p)
            a = self.sk[cls - 1]
            a[0] += np.count_nonzero(gs & p)
            a[1] += np.count_nonzero(gs)
            a[2] += np.count_nonzero(ps & g)
            a[3] += np.count_nonzero(ps)

    def compute(self):
        overall = pixel_results(self.cm)
        metrics = {}
        supported = self.cm.sum(1)[1:] > 0
        for k, col in (('mP', 'P'), ('mR', 'R'), ('mIoU', 'IoU'), ('mDice', 'Dice')):
            metrics[k] = float(np.mean(overall[col][1:][supported])) if supported.any() else None
        for cls, key in enumerate(NAMES, 1):
            for m in ('P', 'R', 'Dice', 'IoU'):
                metrics[f'{key}_{m}'] = float(overall[m][cls]) if supported[cls - 1] else None
        for stage in STAGES:
            cm = self.stage_cm[stage]
            results = pixel_results(cm)
            included = cm.sum(1)[1:] > 0
            for m in ('P', 'R', 'Dice', 'IoU'):
                metrics[f'{stage}_{m}'] = float(results[m][1:][included].mean()) if included.any() else None
        sr = []
        cl = []
        for i, name in enumerate(NAMES):
            gt_hit, gt_total, pred_hit, pred_total = [int(x) for x in self.sk[i]]
            if gt_total == 0:
                metrics[f'{name}_SR'] = None
                metrics[f'{name}_clDice'] = None
                continue
            s = gt_hit / gt_total
            precision = pred_hit / pred_total if pred_total > 0 else 0.0
            cd = 2 * s * precision / (s + precision) if s + precision > 0 else 0.0
            metrics[f'{name}_SR'] = 100 * s
            metrics[f'{name}_clDice'] = 100 * cd
            sr.append(100 * s)
            cl.append(100 * cd)
        metrics['mSR'] = float(np.mean(sr)) if sr else None
        metrics['mclDice'] = float(np.mean(cl)) if cl else None
        return metrics

    def diagnostics(self):
        tp = np.diag(self.cm).astype('int64')
        return {'n_images': self.images,
            'class_support_gt': self.cm.sum(1).tolist(),
            'TP': tp.tolist(),
            'FP': (self.cm.sum(0) - tp).tolist(),
            'FN': (self.cm.sum(1) - tp).tolist(),
            'confusion_matrix_gt_rows_pred_cols': self.cm.tolist(),
            'stage_sample_counts': self.stage_n,
            'stage_unclassified_count': self.stage_unknown,
            'skeleton_accumulators': self.sk.tolist(),
            'stage_macro_policy': 'Macro average over GT-supported foreground classes in each subset',
            'skeleton_policy': 'Per-class pooled skeleton pixels, then macro-average; no postprocessing'}
