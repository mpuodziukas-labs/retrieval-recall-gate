"""Embedding drift oracle: baseline sample vs new sample.

Two signals:
  centroid_shift  1 - cosine(mean baseline vector, mean new vector)
  psi_dims_over   number of dimensions whose PSI (10 bins cut at baseline
                  quantiles) exceeds `psi_dim_cutoff`
Exit 1 when either exceeds its ceiling in the thresholds file.

usage: python3 drift.py --corpus corpus.json --baseline drift_baseline \
           --new drift_clean --thresholds thresholds.json
"""
import argparse
import json
import sys

import numpy as np

from embed import embed_many

BINS = 10
EPS = 1e-4


def _psi_per_dim(base, new):
    qs = np.linspace(0, 1, BINS + 1)[1:-1]
    out = np.zeros(base.shape[1])
    for d in range(base.shape[1]):
        edges = np.quantile(base[:, d], qs)
        b = np.bincount(np.searchsorted(edges, base[:, d], side="right"), minlength=BINS)
        n = np.bincount(np.searchsorted(edges, new[:, d], side="right"), minlength=BINS)
        pb = np.maximum(b / len(base), EPS)
        pn = np.maximum(n / len(new), EPS)
        out[d] = float(np.sum((pn - pb) * np.log(pn / pb)))
    return out


def drift_report(base, new, psi_dim_cutoff=0.25):
    if base.ndim != 2 or new.ndim != 2 or base.shape[1] != new.shape[1]:
        raise ValueError(f"shape mismatch: {base.shape} vs {new.shape}")
    if len(base) == 0 or len(new) == 0:
        raise ValueError("empty sample: refusing to report a pass")
    cb, cn = base.mean(axis=0), new.mean(axis=0)
    denom = float(np.linalg.norm(cb) * np.linalg.norm(cn))
    cos = float(cb @ cn) / denom if denom else 0.0
    psi = _psi_per_dim(base, new)
    return {
        "centroid_shift": 1.0 - cos,
        "psi_dims_over": int(np.sum(psi > psi_dim_cutoff)),
        "dims": base.shape[1],
        "max_psi": float(psi.max()),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--thresholds", required=True)
    args = ap.parse_args(argv)
    with open(args.corpus) as f:
        corpus = json.load(f)
    with open(args.thresholds) as f:
        th = json.load(f)

    try:
        rep = drift_report(
            embed_many(corpus[args.baseline]),
            embed_many(corpus[args.new]),
            th["psi_dim_cutoff"],
        )
    except ValueError as e:
        print(f"DRIFT RED: {e}")
        return 1

    shift_ok = rep["centroid_shift"] <= th["max_centroid_shift"]
    psi_ok = rep["psi_dims_over"] <= th["max_psi_dims_over"]
    print(f"drift {args.baseline} -> {args.new}: {len(corpus[args.baseline])} vs {len(corpus[args.new])} samples")
    print(f"centroid cosine shift {rep['centroid_shift']:.4f}, ceiling {th['max_centroid_shift']:.4f} {'ok' if shift_ok else 'FAIL'}")
    print(f"dims with PSI > {th['psi_dim_cutoff']}: {rep['psi_dims_over']}/{rep['dims']}, ceiling {th['max_psi_dims_over']}/{rep['dims']} {'ok' if psi_ok else 'FAIL'}")
    ok = shift_ok and psi_ok
    print("DRIFT GREEN" if ok else "DRIFT RED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
