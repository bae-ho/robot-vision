"""Generate a small synthetic dataset in VadCLIP format for smoke tests.

Each class c has a hidden prototype; normal snippets are noise around the
Normal prototype, anomalous videos contain one contiguous segment drawn around
their class prototype. Written as .npy + list csv + frame-level gt npy.
"""
import argparse, csv, os
import numpy as np
from data import UCF_CLASSES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="synthetic_data")
    ap.add_argument("--train_per_class", type=int, default=12)
    ap.add_argument("--train_normal", type=int, default=120)
    ap.add_argument("--test_per_class", type=int, default=4)
    ap.add_argument("--test_normal", type=int, default=40)
    ap.add_argument("--noise", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.RandomState(a.seed)
    D = 512
    proto = rng.randn(len(UCF_CLASSES), D).astype(np.float32)
    proto /= np.linalg.norm(proto, axis=1, keepdims=True)
    os.makedirs(os.path.join(a.out, "feat"), exist_ok=True)

    def make(cls, name):
        T = rng.randint(32, 200)
        f = proto[0] * 3 + a.noise * rng.randn(T, D) / np.sqrt(D) * 8
        gt = np.zeros(T * 16, dtype=np.float32)
        if cls != 0:
            L = rng.randint(max(4, T // 8), T // 2)
            s = rng.randint(0, T - L)
            f[s:s + L] = proto[cls] * 3 + a.noise * rng.randn(L, D) / np.sqrt(D) * 8
            gt[s * 16:(s + L) * 16] = 1
        p = os.path.abspath(os.path.join(a.out, "feat", name + ".npy"))
        np.save(p, f.astype(np.float32))
        return p, gt

    for split, npc, nn in [("train", a.train_per_class, a.train_normal),
                           ("test", a.test_per_class, a.test_normal)]:
        rows, gts = [], []
        for c, cname in enumerate(UCF_CLASSES):
            for k in range(nn if c == 0 else npc):
                p, gt = make(c, f"{split}_{cname}{k:03d}")
                rows.append((p, cname)); gts.append(gt)
        with open(os.path.join(a.out, f"{split}.csv"), "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["path", "label"]); w.writerows(rows)
        if split == "test":
            np.save(os.path.join(a.out, "gt_test.npy"), np.concatenate(gts))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
