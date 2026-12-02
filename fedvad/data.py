"""Data loading for VadCLIP-format precomputed CLIP features.

Train/test lists are CSV files with a header and columns ``path,label``
(VadCLIP's data/list/ucf_CLIP_rgb*.csv format). Each ``path`` is an .npy file
holding a [T, 512] array of CLIP ViT-B/16 snippet features (one row per
16-frame snippet). ``label`` is the event class name, e.g. "Normal", "Abuse".

The test ground truth is VadCLIP's frame-level gt npy: one 0/1 value per frame,
all test videos concatenated in list order, 16 frames per snippet.
"""
import csv
import os
import numpy as np
import torch
from torch.utils.data import Dataset

UCF_CLASSES = ["Normal", "Abuse", "Arrest", "Arson", "Assault", "Burglary", "Explosion",
               "Fighting", "RoadAccidents", "Robbery", "Shooting", "Shoplifting",
               "Stealing", "Vandalism"]


def read_list(path, root_remap=None):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            p = r["path"]
            if root_remap:
                old, new = root_remap.split(":", 1)
                p = p.replace(old, new, 1)
            rows.append((p, r["label"]))
    return rows


def normalize_label(lab, classes):
    """VadCLIP lists use 'Normal'/'Abuse'/... ; tolerate 'Testing_Normal' etc."""
    if lab in classes:
        return classes.index(lab)
    for i, c in enumerate(classes):
        if c.lower() in lab.lower():
            return i
    raise ValueError(f"unknown label {lab}")


def pad_or_sample(feat, max_len):
    T = feat.shape[0]
    if T > max_len:  # uniform sampling, as in VadCLIP
        idx = np.linspace(0, T - 1, max_len).round().astype(int)
        feat, T = feat[idx], max_len
    out = np.zeros((max_len, feat.shape[1]), dtype=np.float32)
    out[:T] = feat
    return out, T


class FeatureDataset(Dataset):
    def __init__(self, rows, classes, max_len=256, cache=True):
        self.rows, self.classes, self.max_len = rows, classes, max_len
        self.labels = [normalize_label(l, classes) for _, l in rows]
        self._cache = {} if cache else None

    def __len__(self):
        return len(self.rows)

    def _load(self, i):
        if self._cache is not None and i in self._cache:
            return self._cache[i]
        f = np.load(self.rows[i][0]).astype(np.float32)
        if self._cache is not None:
            self._cache[i] = f
        return f

    def __getitem__(self, i):
        feat, T = pad_or_sample(self._load(i), self.max_len)
        return torch.from_numpy(feat), T, self.labels[i]


def split_by_event(rows, classes, num_clients, seed=0):
    """Non-IID split: each anomaly class goes to exactly one client (round robin
    after shuffling), Normal videos are spread evenly over all clients."""
    rng = np.random.RandomState(seed)
    anomaly = [c for c in classes if c != "Normal"]
    order = rng.permutation(len(anomaly))
    owner = {anomaly[j]: k % num_clients for k, j in enumerate(order)}
    client_rows = [[] for _ in range(num_clients)]
    normals = [r for r in rows if classes[normalize_label(r[1], classes)] == "Normal"]
    for k, idx in enumerate(rng.permutation(len(normals))):
        client_rows[k % num_clients].append(normals[idx])
    for r in rows:
        c = classes[normalize_label(r[1], classes)]
        if c != "Normal":
            client_rows[owner[c]].append(r)
    client_classes = [sorted({normalize_label(l, classes) for _, l in cr}) for cr in client_rows]
    return client_rows, client_classes


def load_test(rows, classes, gt_path, max_len_eval=None):
    """Returns list of (feat[T,512], label) and per-video frame gt arrays."""
    gt = np.load(gt_path)
    feats, gts, pos = [], [], 0
    for p, l in rows:
        f = np.load(p).astype(np.float32)
        n = f.shape[0] * 16
        gts.append(gt[pos:pos + n]); pos += n
        feats.append((f, normalize_label(l, classes)))
    if pos != len(gt):
        print(f"[warn] gt length {len(gt)} != 16*sum(T) {pos}; check list/gt pairing")
    return feats, gts
