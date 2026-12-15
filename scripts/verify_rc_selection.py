"""Re-run DASS-RC selection from a cached run and compare it with the selection used for training.

Read-only, CPU-only (numpy): no GPU, TensorFlow or generator needed. It loads
`<checkpoints>/data/rc_cache.npz` (E_d features / logits and the NC result of the candidate pool),
`rc_nc_confirmed.json` and `rc_params.json`, re-runs `dass.selection.rc.select_class` for every
selection method and checks that the chosen synthetic image IDs equal `rc_selections/final.json`.
It also prints, per class, the facts reviewers ask about for A0 vs A6: same eligible pool, same budget.

    python scripts/verify_rc_selection.py /data/honghanh/results/ISIC2016/checkpoints_isic_rc1
    python scripts/verify_rc_selection.py <checkpoints_dir> --seed 2026 --methods A0_random A6_dass_rc

Exit code 0 = every method reproduced exactly; 1 = at least one mismatch.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from dass.selection.rc import RC_SELECTION_METHODS, NCResult, RCParams, select_class


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoints", type=Path, help="checkpoints_<run_tag> directory of a DASS-RC run")
    ap.add_argument("--seed", type=int, default=2026, help="global `seed` of the run config (default 2026)")
    ap.add_argument("--methods", nargs="+", default=list(RC_SELECTION_METHODS))
    ap.add_argument("--selection", default="final", help="rc_selections/<name>.json to compare with")
    args = ap.parse_args()

    data = args.checkpoints / "data"
    saved = json.loads((data / "rc_selections" / f"{args.selection}.json").read_text())
    p = json.loads((data / "rc_params.json").read_text())
    params = RCParams(**{k: p[k] for k in ("eta", "mu_percentile", "sigma", "alpha", "delta", "lam")})
    confirmed = json.loads((data / "rc_nc_confirmed.json").read_text())
    classes = list(saved["meta"]["classes"])          # order = class index (0, 1)
    cache = np.load(data / "rc_cache.npz", allow_pickle=False)
    print(f"run: {args.checkpoints.name} | params: {params} | seed: {args.seed}")

    ok = True
    for cls_idx, c in enumerate(classes):
        names = [str(n) for n in cache[f"{c}__pool_names"]]
        nc = NCResult(tau=float(cache["tau"]), nn_dist=cache[f"{c}__nc_dist"], nn_index=cache[f"{c}__nc_index"],
                      pixel_duplicate=cache[f"{c}__nc_pixel"], suspect=cache[f"{c}__nc_suspect"],
                      pool_duplicate_of=cache[f"{c}__nc_dup_of"])
        idx = {n: i for i, n in enumerate(names)}
        keep = nc.keep({idx[n] for n in confirmed.get(c, [])})
        k = len(cache[f"{c}__real_logit"])             # K_c = N_c (real training images of class c)
        res = select_class(pool_emb=cache[f"{c}__pool_feat"], pool_logit=cache[f"{c}__pool_logit"],
                           real_emb=cache[f"{c}__real_feat"], real_logit=cache[f"{c}__real_logit"], cls=cls_idx,
                           nc_keep=keep, k_target=k, params=params, seed=args.seed, methods=tuple(args.methods))
        eligible = {names[i] for i in res.eligible}
        print(f"\nclass {c}: pool {len(names)} | after NC {int(keep.sum())} | eligible (NC + gate) {len(eligible)} "
              f"| K_c {k} | budget {res.budget} (shortfall {res.shortfall})")
        for m in args.methods:
            mine = sorted(names[i] for i in res.selections[m])
            ref = sorted(saved["selections"][m][c])
            same = mine == ref
            inside = set(ref) <= eligible
            ok &= same and inside
            print(f"  {m:<18} n={len(ref):>5}  reproduced={'yes' if same else 'NO'}  "
                  f"subset_of_eligible={'yes' if inside else 'NO'}")
    print("\nALL SELECTIONS REPRODUCED" if ok else "\nMISMATCH FOUND")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
