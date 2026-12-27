"""S1 tile-local components. No GT, parent IDs or archive labels in scoring features."""
import cv2
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold

MIN_REGION = 10
CUTS = (0.50, 0.84)
RETENTION = 0.996
FEATURES = ['log_area', 'fill', 'elongation', 'edge', 'mean_score', 'peak_score',
            'score_sd', 'core_fraction', 'invalid_fraction']
for channel in ('VH', 'VV', 'VH_minus_VV'):
    FEATURES.extend([channel + suffix for suffix in ('_mean', '_sd', '_contrast', '_tile_sd')])


def components(x, prob, valid, threshold):
    """Return features, area and component coordinates for one native grid tile."""
    assert prob.shape == valid.shape == x.shape[:2] == (256, 256)
    binary = (prob >= np.float32(threshold)).astype(np.uint8)
    if not binary.any():
        return None
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    keep = np.flatnonzero(stats[1:, 4] >= MIN_REGION) + 1
    if not len(keep):
        return None
    left, top, width, height, area = stats[keep].T.astype(np.int64)
    pos = np.flatnonzero(binary)
    lab = labels.ravel()[pos]
    def mean(values):
        return np.bincount(lab, weights=values, minlength=n)[keep] / area
    def std(values, mu):
        return np.sqrt(np.maximum(mean(values ** 2) - mu ** 2, 0))
    p = prob.ravel()[pos].astype(float)
    peak = np.zeros(n)
    np.maximum.at(peak, lab, p)
    edge = (left == 0) | (top == 0) | (left+width == 256) | (top+height == 256)
    cols = [np.log1p(area), area/(width*height), np.minimum(width,height)/np.maximum(width,height),
            edge, mean(p), peak[keep], std(p, mean(p)), mean(p >= .95), mean(~valid.ravel()[pos])]
    for ch in (x[..., 0], x[..., 1], x[..., 0]-x[..., 1]):
        values = ch.ravel()[pos].astype(float)
        mu = mean(values)
        # Context relative to local 33 x 33 boxes in shifted, clipped backscatter.
        local = cv2.blur(ch, (33, 33)).ravel()[pos]
        cols.extend([mu, std(values, mu), mu - mean(local), np.full(len(keep), np.std(ch))])
    features = np.column_stack(cols).astype(np.float32)
    assert features.shape == (len(area), len(FEATURES)) and np.isfinite(features).all()
    return features, area, (pos, lab, keep)


def extract_tiles(images, probs, valid, targets, threshold):
    """Attach overlap counts only after candidate generation. Tiny components always pass."""
    features, counts, locations = [], [], []
    assert len(images) == len(probs) == len(valid) == len(targets)
    for j, (x, p, v, y) in enumerate(zip(images, probs, valid, targets)):
        result = components(x, p, v, threshold)
        if result is None:
            continue
        feats, areas, (pos, lab, keep) = result
        tp = np.bincount(lab, weights=y.ravel()[pos], minlength=int(lab.max())+1)[keep].astype(np.int64)
        assert ((0 <= tp) & (tp <= areas)).all()
        features.append(feats)
        counts.append(np.column_stack((tp, areas-tp)))
        locations.append(np.column_stack((np.full(len(tp), j), keep)))
    if not features:
        return np.empty((0, len(FEATURES)), np.float32), np.empty((0, 2), int), np.empty((0, 2), int)
    return np.vstack(features), np.vstack(counts), np.vstack(locations)


def fit_regions(features, counts, parents, guard):
    """OOF mining within TRAIN. The control and mined trees differ only in sample weights."""
    area = counts.sum(1)
    purity = counts[:, 0] / area
    weight = np.sqrt(area).clip(max=100)
    assert len(np.unique(parents)) >= 5 and (purity > 0).any() and (purity == 0).any()
    def train(ix, w, trees):
        guard()
        return ExtraTreesRegressor(n_estimators=trees, min_samples_leaf=5, max_depth=14,
                                   max_features=.75, random_state=42, n_jobs=2).fit(
                                       features[ix], purity[ix], sample_weight=w[ix])
    oof = np.full(len(area), np.nan)
    for fit, held in GroupKFold(5).split(features, groups=parents):
        assert not set(parents[fit]).intersection(parents[held])
        oof[held] = train(fit, weight, 48).predict(features[held])
    assert np.isfinite(oof).all()
    # Only complete misses of the oil mask can become hard negatives.
    neg = np.flatnonzero(purity == 0)
    order = neg[np.argsort(-oof[neg]*weight[neg], kind='stable')]
    hard = order[:max(1, len(neg)//5)]
    hard = hard[oof[hard] > 0]
    if not len(hard):
        raise ValueError('No hard negatives found. Check TRAIN candidates.')
    boosted = weight.copy()
    boosted[hard] *= 4
    ix = np.arange(len(area))
    return {'region': train(ix, weight, 128), 'mined': train(ix, boosted, 128)}, hard, oof


def freeze_cutoff(scores, counts, baseline_tp):
    """Largest cutoff preserving the required fraction of all routed calibration TP."""
    assert baseline_tp > 0 and np.isfinite(scores).all()
    assert 0 < counts[:, 0].sum() <= baseline_tp
    order = np.argsort(scores, kind='stable')
    lost = np.cumsum(counts[order, 0], dtype=np.int64)
    i = np.searchsorted(lost, int((1 - RETENTION)*baseline_tp), side='right')
    cutoff = float(scores[order[i]]) if i < len(order) else 1.0
    assert counts[scores < cutoff, 0].sum() <= (1-RETENTION)*baseline_tp
    return cutoff


def reject_counts(before, rejected):
    """Rejected TP turn into FN. Rejected FP turn into TN."""
    drop_tp, drop_fp = rejected.sum(axis=0)
    after = np.asarray(before, dtype=np.int64) + np.array([-drop_tp, -drop_fp, drop_tp, drop_fp])
    assert after.min() >= 0 and after.sum() == sum(before)
    return after
