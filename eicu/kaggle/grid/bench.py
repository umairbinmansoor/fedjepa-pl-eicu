"""GPU vs CPU timing: 2 rounds of FedJEPA (E=3) on the largest federation, fold 0. Prints seconds per round."""
import os, sys, time, json
import torch
dev = sys.argv[1]
os.environ["FEDJEPA_DEVICE"] = dev
import fl; fl.DEVICE = dev
from common import prepare
from pretext import OBJECTIVES
P = prepare(0, 0, "k20d0")
Z, m, tr, site, K = P["Z"], P["m"], P["tr"], P["site"], P["K"]
parts = [dict(x=torch.from_numpy(Z[tr[site[tr] == k]]), v=torch.from_numpy(m[tr[site[tr] == k]])) for k in range(K)]
torch.set_num_threads(int(sys.argv[2]) if len(sys.argv) > 2 else 1)
out = {"device": dev, "threads": torch.get_num_threads(), "K": K, "train_stays": int(len(tr)), "pos_rate": round(float(P["y"].mean()), 4)}
for name in ["jepa", "contrast"]:
    t = time.time()
    fl.fed_train(lambda: OBJECTIVES[name](Z.shape[-1]), lambda mod, b, g: mod.loss(b["x"], b["v"], g), parts,
                 rounds=2, local_epochs=3, bs=32, seed=0, after_step=lambda mod, p: mod.after_step(p))
    out[name + "_sec_per_round"] = round((time.time() - t) / 2, 1)
print("BENCH", json.dumps(out), flush=True)
