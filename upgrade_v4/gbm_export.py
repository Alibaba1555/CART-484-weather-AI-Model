"""Flatten LightGBM boosters into plain arrays a stdlib-only runtime can walk."""
import numpy as np


def flatten(booster):
    """Return dict of arrays: feat, thr, left, right (internal nodes), leaf values, tree roots.

    Children >= 0 index internal nodes; children < 0 encode leaf ~child.
    A tree that is a single leaf gets root = ~leaf_index.
    Trees are stored in booster order (for multiclass: class = tree index % n_class).
    """
    model = booster.dump_model()
    feat, thr, left, right, leaf, roots = [], [], [], [], [], []

    def walk(node):
        if 'leaf_value' in node and 'split_index' not in node:
            leaf.append(node['leaf_value'])
            return ~(len(leaf) - 1)
        if node.get('decision_type', '<=') != '<=':
            raise ValueError('Only numerical <= splits are supported')
        idx = len(feat)
        feat.append(node['split_feature'])
        thr.append(node['threshold'])
        left.append(0)
        right.append(0)
        left[idx] = walk(node['left_child'])
        right[idx] = walk(node['right_child'])
        return idx

    for tree in model['tree_info']:
        roots.append(walk(tree['tree_structure']))
    thr64 = np.array(thr, np.float64)
    # Round each threshold DOWN to float32: for float32 inputs x,
    # x <= t  <=>  x <= t32, because no float32 lies in (t32, t].
    thr32 = thr64.astype(np.float32)
    up = thr32.astype(np.float64) > thr64
    thr32[up] = np.nextafter(thr32[up], np.float32(-np.inf))
    children = np.array(left + right + roots, np.int64)
    if len(children) and (children.max() > 32767 or children.min() < -32768):
        raise ValueError('booster too large for int16 node indices')
    return dict(feat=np.array(feat, np.int16), thr=thr32,
                left=np.array(left, np.int16), right=np.array(right, np.int16),
                leaf=np.array(leaf, np.float32), roots=np.array(roots, np.int16),
                n_class=model.get('num_class', 1))


def predict_flat(flat, X):
    """NumPy re-implementation of the walk, for checking the export."""
    X = np.asarray(X, np.float32).astype(np.float64)
    n_class = flat['n_class']
    out = np.zeros((len(X), n_class))
    feat, thr, left, right, leaf = flat['feat'], flat['thr'], flat['left'], flat['right'], flat['leaf']
    for t, root in enumerate(flat['roots']):
        node = np.full(len(X), root, np.int64)
        active = node >= 0
        while active.any():
            i = node[active]
            go_left = X[active, feat[i]] <= thr[i]
            node[active] = np.where(go_left, left[i], right[i])
            active = node >= 0
        out[:, t % n_class] += leaf[~node].astype(np.float64)
    return out[:, 0] if n_class == 1 else out
