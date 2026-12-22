"""Add the exploratory Fed-TCN predictions (RES/ftx) to the main prediction files (RES/down_ext),
in place, so that analyze_eicu.py scores them unchanged. Run on copies only (Kaggle working dir).

Usage: python merge_ftx.py <results dir> <horizon>
"""
import glob
import os
import sys

import numpy as np

res, h = sys.argv[1], int(sys.argv[2])
n = 0
for fx in sorted(glob.glob(os.path.join(res, "**", f"ftx_h{h}_*.npz"), recursive=True)):
    tag = os.path.basename(fx)[len("ftx_"):]
    main = [p for p in glob.glob(os.path.join(res, "**", f"preds_{tag}"), recursive=True) if "down_ext" in p]
    assert len(main) >= 1, f"no main predictions for {tag}"
    with np.load(main[0], allow_pickle=True) as d:
        D = {k: d[k] for k in d.files}
    with np.load(fx, allow_pickle=True) as e:
        assert np.array_equal(e["te"], D["te"]), f"test indices differ for {tag}"
        keys = [str(k) for k in D["keys"]]
        P = list(D["P"])
        for k, p in zip(e["keys"], e["P"]):
            k = str(k)
            assert k not in keys, f"{k} already present in {tag}"
            keys.append(k)
            P.append(p)
    D["keys"], D["P"] = np.array(keys), np.stack(P)
    np.savez_compressed(main[0] + ".tmp.npz", **D)
    os.replace(main[0] + ".tmp.npz", main[0])
    n += 1
print("merged", n, "files", flush=True)
