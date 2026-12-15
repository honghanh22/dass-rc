"""Smoke test of the DASS-RC selector on synthetic features (CPU, no data, no GPU, ~seconds).

Builds a toy two-class problem in a 32-d feature space: real training embeddings/logits for each class and a larger
candidate pool, then runs the same `select_class` used by `dass rc-select` for every selection method and prints the
funnel (pool -> NC -> gate -> budget) and the selected counts. It checks the invariants reviewers rely on:
all methods choose from the same eligible set and return exactly the per-class budget K_c = N_c.

    python scripts/rc_selection_demo.py
"""

from __future__ import annotations

import numpy as np

from dass.selection.rc import RC_SELECTION_METHODS, RCParams, nc_check, nc_threshold, select_class


def main() -> None:
    rng = np.random.default_rng(0)
    dim, n_real, pool_mult = 32, {0: 120, 1: 30}, 3
    centers = {0: rng.normal(0, 1, dim), 1: rng.normal(0, 1, dim) + 1.5}
    real = {c: centers[c] + rng.normal(0, 1, (n, dim)) for c, n in n_real.items()}
    w = centers[1] - centers[0]                                   # toy "E_d" logit direction
    logit = lambda x: (x - (centers[0] + centers[1]) / 2) @ w / np.linalg.norm(w)  # noqa: E731
    train_all = np.concatenate([real[0], real[1]])
    tau, _ = nc_threshold(train_all, 0.01)
    params = RCParams(eta=1.0, mu_percentile=50.0, sigma=1.0, alpha=0.5, delta=0.0, lam=0.01)

    for c, n in n_real.items():
        pool = centers[c] + rng.normal(0, 1.3, (pool_mult * n, dim))   # wider than real: candidates may fail NC or the gate
        nc = nc_check(pool, train_all, tau)
        res = select_class(pool_emb=pool, pool_logit=logit(pool), real_emb=real[c], real_logit=logit(real[c]), cls=c,
                           nc_keep=nc.keep(set()), k_target=n, params=params, seed=2026,
                           methods=RC_SELECTION_METHODS)
        eligible = set(res.eligible.tolist())
        print(f"class {c}: pool {len(pool)} | after NC {int(nc.keep(set()).sum())} | eligible {len(eligible)} "
              f"| budget {res.budget} (K_c = {n})")
        for m, ids in res.selections.items():
            assert len(ids) == res.budget and set(ids) <= eligible and len(set(ids)) == len(ids), m
            print(f"  {m:<18} selected {len(ids)}")
        a0, a6 = set(res.selections["A0_random"]), set(res.selections["A6_dass_rc"])
        print(f"  overlap A0 ∩ A6 = {len(a0 & a6)} / {res.budget}")
    print("OK: every method selected exactly K_c distinct images from the same eligible pool")


if __name__ == "__main__":
    main()
