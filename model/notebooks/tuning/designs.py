"""Score a few pre-chosen final-ensemble designs from the out-of-fold predictions (no test data)."""
import sys
import numpy as np
from sklearn.metrics import f1_score
import cv

m, _ = cv.pool()
y = m["y"].to_numpy()


def oof(name):
    p = np.zeros((len(m), 15))
    for k in range(5):
        r = np.load(f"{cv.OUT}/{name}_f{k}.npz")
        p[r["idx"]] = r["p"]
    return p


for design in sys.argv[1:]:
    names = design.split("+")
    p = np.mean([oof(n) for n in names], 0)
    pred = p.argmax(1)
    print(f"{design:70s} acc={np.mean(pred == y):.3f} f1={f1_score(y, pred, average='macro'):.3f}")
