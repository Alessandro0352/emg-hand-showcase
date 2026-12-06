"""M5: builds a test file where close and open alternate, from the S1 test file.
Each piece = the rest before a repetition + the repetition itself.
Usage (from the python folder): python make_alternating.py"""
import numpy as np

d = np.load("../data/sim/S1_test.npz")
lab, rep = d["label"], d["rep"]


def piece(cls, r):
    """Sample indices of the rest before repetition r of class cls, plus the repetition."""
    move = np.flatnonzero((lab == cls) & (rep == r))
    start = move[0]
    while start > 0 and lab[start - 1] == 0:      # go back over the rest before it
        start -= 1
    return np.arange(start, move[-1] + 1)


order = [(1, 5), (2, 5), (1, 6), (2, 6)]           # (class, repetition): close, open, close, open
idx = np.concatenate([piece(c, r) for c, r in order] + [piece(1, 5)[:3000]])   # + 3 s of rest
out = {k: d[k][idx] for k in ["emg", "acc", "label", "rep", "true_class"]}
np.savez("../data/sim/S1_alternato.npz", **out)

for c, r in order:
    print(f"classe {c}, ripetizione {r}: {len(piece(c, r))} campioni")
print(f"Totale {len(idx)} campioni = {len(idx) / 1000:.1f} s")
