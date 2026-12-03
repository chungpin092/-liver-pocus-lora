"""
FID / KID with repeated subsampling WITHOUT replacement (10,000 iterations),
comparing several checkpoints (e.g. hemorrhage v3 step 6000 vs step 10000)
against real images.

Why subsample m < n:
  Drawing 500 out of 500 *without* replacement always returns the same 500
  images, so every iteration would give the identical FID (zero spread).
  Without-replacement resampling therefore draws a smaller subset m (default
  250 = half) each time. This is the "subsampling" bootstrap (Politis & Romano).
  FID is biased upward at small sample size, so FID at m=250 is larger than FID
  at n=500 -- compare checkpoints at the SAME m, and report the full-n value as
  the point estimate.

Pairing:
  In each iteration the SAME real-image subset is used for every checkpoint
  (when they share the real folder), so the per-iteration difference
  (ckpt B - ckpt A) is a paired comparison.

Usage (Windows paths are fine):
  python evaluation/fid_kid_bootstrap.py ^
      --names 6000 10000 ^
      --gen  D:/hem_v3/gen_step6000  D:/hem_v3/gen_step10000 ^
      --real D:/hem_v3/real500 ^
      --n 500 --m 250 --iters 10000 --out evaluation/results/fid_kid_v3

  --real takes one folder (shared by all checkpoints) or one folder per checkpoint.

Outputs (in --out):
  bootstrap_iters.csv     every iteration's FID / KID per checkpoint
  summary.txt             full-n point estimates, subsample distribution, paired difference
  fid_kid_bootstrap.png   histograms, one panel per checkpoint + difference panel
  features/*.npz          cached Inception features (delete to recompute)

Requires: pip install torch torchvision pytorch-fid scipy matplotlib pillow numpy
"""
import argparse
import csv
import hashlib
import os
import time

import numpy as np
from PIL import Image
from scipy import linalg

IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")


# ----------------------------------------------------------------------------- files
def list_images(folder, n, seed):
    files = sorted(
        os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(IMG_EXT)
    )
    if len(files) < n:
        raise SystemExit(f"[error] {folder} has only {len(files)} images, need --n {n}")
    if len(files) > n:  # reproducible random pick of n
        rng = np.random.default_rng(seed)
        files = sorted(rng.choice(files, n, replace=False).tolist())
    return files


# ----------------------------------------------------------------------------- features
def inception_features(files, device, batch_size, cache_dir):
    key = hashlib.sha1("\n".join(os.path.abspath(f) for f in files).encode()).hexdigest()[:16]
    cache = os.path.join(cache_dir, f"feat_{key}.npz")
    if os.path.exists(cache):
        return np.load(cache)["feat"]

    import torch
    from pytorch_fid.inception import InceptionV3

    model = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(device).eval()
    feats = []
    with torch.no_grad():
        for i in range(0, len(files), batch_size):
            batch = []
            for f in files[i:i + batch_size]:
                # ultrasound is grayscale -> replicate to 3 channels; InceptionV3 wrapper
                # resizes to 299 and normalises exactly like pytorch-fid
                im = Image.open(f).convert("RGB")
                batch.append(np.asarray(im, dtype=np.float32) / 255.0)
            sizes = {b.shape for b in batch}
            if len(sizes) > 1:  # mixed sizes -> resize to the first one
                h, w = batch[0].shape[:2]
                batch = [np.asarray(Image.fromarray((b * 255).astype(np.uint8)).resize((w, h),
                         Image.BICUBIC), dtype=np.float32) / 255.0 for b in batch]
            x = torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2).to(device)
            out = model(x)[0].squeeze(-1).squeeze(-1)
            feats.append(out.cpu().numpy().astype(np.float64))
            print(f"    features {min(i + batch_size, len(files))}/{len(files)}", end="\r")
    print()
    feat = np.concatenate(feats)
    os.makedirs(cache_dir, exist_ok=True)
    np.savez_compressed(cache, feat=feat, files=np.array(files))
    return feat


# ----------------------------------------------------------------------------- metrics
def _sqrtm(a):
    try:  # scipy < 1.16
        return linalg.sqrtm(a, disp=False)[0]
    except TypeError:  # scipy >= 1.16 removed `disp`
        return linalg.sqrtm(a)


def fid_standard(x, y):
    """Reference FID (same formula as pytorch-fid, scipy sqrtm)."""
    mu1, mu2 = x.mean(0), y.mean(0)
    s1, s2 = np.cov(x, rowvar=False), np.cov(y, rowvar=False)
    covmean = _sqrtm(s1.dot(s2))
    if not np.isfinite(covmean).all():
        off = np.eye(s1.shape[0]) * 1e-6
        covmean = _sqrtm((s1 + off).dot(s2 + off))
    covmean = covmean.real
    d = mu1 - mu2
    return float(d.dot(d) + np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean))


def fid_fast(x, y):
    """Exact FID via the m x m trick: tr sqrt(S1 S2) = nuclear norm of A B^T,
    where S1 = A^T A, S2 = B^T B (A, B = centred features / sqrt(m-1)).
    Identical to fid_standard but ~1000x faster when m << 2048."""
    a = (x - x.mean(0)) / np.sqrt(len(x) - 1)
    b = (y - y.mean(0)) / np.sqrt(len(y) - 1)
    d = x.mean(0) - y.mean(0)
    nuc = np.linalg.svd(a @ b.T, compute_uv=False).sum()
    return float(d.dot(d) + (a * a).sum() + (b * b).sum() - 2 * nuc)


def poly_kernel(x, y):
    """KID kernel (Binkowski et al. 2018): k(x,y) = (x.y / d + 1)^3"""
    return (x @ y.T / x.shape[1] + 1.0) ** 3


def kid_from_kernels(kxx, kyy, kxy):
    """Unbiased MMD^2 estimate."""
    m, n = kxx.shape[0], kyy.shape[0]
    t_xx = (kxx.sum() - np.trace(kxx)) / (m * (m - 1))
    t_yy = (kyy.sum() - np.trace(kyy)) / (n * (n - 1))
    return float(t_xx + t_yy - 2 * kxy.mean())


# ----------------------------------------------------------------------------- stats
def describe(v):
    lo, hi = np.percentile(v, [2.5, 97.5])
    return dict(mean=v.mean(), sd=v.std(ddof=1), median=np.median(v), lo=lo, hi=hi)


def fmt(d, scale=1.0, nd=3):
    return (f"mean={d['mean'] * scale:.{nd}f}  SD={d['sd'] * scale:.{nd}f}  "
            f"median={d['median'] * scale:.{nd}f}  95% interval=[{d['lo'] * scale:.{nd}f}, "
            f"{d['hi'] * scale:.{nd}f}]")


# ----------------------------------------------------------------------------- plot
def plot(out_png, names, fid_full, kid_full, fid_it, kid_it, m, n, iters):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    series = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # validated categorical slots 1-4
    neutral, ink, ink2, grid = "#8a8a8a", "#1f1f1f", "#5c5c5c", "#e6e6e6"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": grid, "axes.labelcolor": ink2,
                         "xtick.color": ink2, "ytick.color": ink2, "axes.titlecolor": ink})

    k = len(names)
    ncol = k + (1 if k == 2 else 0)
    fig, axes = plt.subplots(2, ncol, figsize=(4.2 * ncol, 6.6), squeeze=False)

    rows = [("FID", fid_it, fid_full, 1.0, 2), ("KID x1000", kid_it, kid_full, 1000.0, 3)]
    for r, (label, its, full, sc, nd) in enumerate(rows):
        for c, nm in enumerate(names):
            ax = axes[r, c]
            v = its[nm] * sc
            d = describe(v)
            # each checkpoint on its own x-range (include the dashed full-n value)
            lo, hi = np.percentile(v, [0.05, 99.95])
            lo, hi = min(lo, full[nm] * sc), max(hi, full[nm] * sc)
            pad = (hi - lo) * 0.06
            bins = np.linspace(lo - pad, hi + pad, 50)
            ax.hist(v, bins=bins, color=series[c], edgecolor="white", linewidth=0.4)
            ax.set_ylim(0, ax.get_ylim()[1] * 1.45)  # headroom for the text box
            ax.axvspan(d["lo"], d["hi"], color=series[c], alpha=0.10, lw=0)
            ax.axvline(d["mean"], color=ink, lw=1.5)
            ax.axvline(full[nm] * sc, color=ink, lw=1.5, ls="--")
            ax.set_title(f"{label} - step {nm}", loc="left", fontsize=10, fontweight="bold")
            ax.text(0.98, 0.95,
                    f"subsample m={m}: mean {d['mean']:.{nd}f}\n"
                    f"95% interval [{d['lo']:.{nd}f}, {d['hi']:.{nd}f}]\n"
                    f"all n={n} (dashed): {full[nm] * sc:.{nd}f}",
                    transform=ax.transAxes, ha="right", va="top", fontsize=8, color=ink,
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=grid))
            ax.set_xlabel(f"{label} (lower = closer to real)")
            ax.set_ylabel("iterations" if c == 0 else "")
            ax.grid(axis="y", color=grid, lw=0.6)
            ax.set_axisbelow(True)
        if k == 2:
            a, b = names
            diff = (its[b] - its[a]) * sc
            d = describe(diff)
            ax = axes[r, 2]
            ax.hist(diff, bins=50, color=neutral, edgecolor="white", linewidth=0.4)
            ax.set_ylim(0, ax.get_ylim()[1] * 1.45)
            ax.axvspan(d["lo"], d["hi"], color=neutral, alpha=0.15, lw=0)
            ax.axvline(0, color=ink, lw=1.0, ls=":")
            ax.axvline(d["mean"], color=ink, lw=1.5)
            p_better = (diff < 0).mean() * 100
            ax.set_title(f"{label} difference: {b} - {a}", loc="left", fontsize=10,
                         fontweight="bold")
            ax.text(0.98, 0.95,
                    f"mean {d['mean']:+.{nd}f}\n95% interval [{d['lo']:+.{nd}f}, "
                    f"{d['hi']:+.{nd}f}]\nstep {b} lower in {p_better:.1f}% of iters",
                    transform=ax.transAxes, ha="right", va="top", fontsize=8, color=ink,
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=grid))
            ax.set_xlabel(f"< 0 means step {b} is closer to real")
            ax.grid(axis="y", color=grid, lw=0.6)
            ax.set_axisbelow(True)

    fig.suptitle(f"FID / KID - {iters:,} iterations, {m} of {n} images drawn WITHOUT "
                 f"replacement each time (same real subset for every checkpoint)\n"
                 f"solid line = subsample mean, shaded = 2.5-97.5th percentile, "
                 f"dashed = value on all {n} images", fontsize=9.5, color=ink2, x=0.01,
                 ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--names", nargs="+", required=True, help="checkpoint labels, e.g. 6000 10000")
    ap.add_argument("--gen", nargs="+", required=True, help="generated-image folder per checkpoint")
    ap.add_argument("--real", nargs="+", required=True,
                    help="one real folder shared by all, or one per checkpoint")
    ap.add_argument("--n", type=int, default=500, help="images per set (default 500)")
    ap.add_argument("--m", type=int, default=250, help="subset size per iteration, must be < n")
    ap.add_argument("--iters", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch", type=int, default=50)
    ap.add_argument("--device", default=None, help="cuda / cpu (default: auto)")
    ap.add_argument("--out", default="evaluation/results/fid_kid_bootstrap")
    args = ap.parse_args()

    names, k = args.names, len(args.names)
    if len(args.gen) != k:
        raise SystemExit("[error] --gen needs one folder per --names entry")
    if len(args.real) not in (1, k):
        raise SystemExit("[error] --real needs 1 folder or one per --names entry")
    if args.m >= args.n:
        raise SystemExit(f"[error] --m ({args.m}) must be smaller than --n ({args.n}): drawing "
                         f"all {args.n} without replacement gives the same set every time.")
    reals = args.real if len(args.real) == k else args.real * k
    shared_real = len(set(os.path.abspath(r) for r in reals)) == 1

    if args.device is None:
        import torch
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    cache_dir = os.path.join(args.out, "features")

    print(f"[1/3] Inception-v3 pool3 features (device={args.device})")
    feat_g, feat_r = {}, {}
    for nm, g, r in zip(names, args.gen, reals):
        print(f"  step {nm}: generated  {g}")
        feat_g[nm] = inception_features(list_images(g, args.n, args.seed), args.device,
                                        args.batch, cache_dir)
        print(f"  step {nm}: real       {r}")
        feat_r[nm] = inception_features(list_images(r, args.n, args.seed), args.device,
                                        args.batch, cache_dir)

    print(f"[2/3] full-set point estimates (n={args.n})")
    fid_full, kid_full, kern = {}, {}, {}
    for nm in names:
        g, r = feat_g[nm], feat_r[nm]
        fid_full[nm] = fid_standard(g, r)
        kern[nm] = (poly_kernel(g, g), poly_kernel(r, r), poly_kernel(g, r))
        kid_full[nm] = kid_from_kernels(*kern[nm])
        check = fid_fast(g, r)
        assert abs(check - fid_full[nm]) < 1e-3 * max(1.0, fid_full[nm]), (check, fid_full[nm])
        print(f"  step {nm}: FID={fid_full[nm]:.3f}  KID={kid_full[nm]:.6f}")

    print(f"[3/3] {args.iters} iterations, m={args.m} of n={args.n}, without replacement")
    rng = np.random.default_rng(args.seed)
    fid_it = {nm: np.empty(args.iters) for nm in names}
    kid_it = {nm: np.empty(args.iters) for nm in names}
    t0 = time.time()
    for it in range(args.iters):
        idx_r_shared = rng.choice(args.n, args.m, replace=False)
        for nm in names:
            ig = rng.choice(args.n, args.m, replace=False)
            ir = idx_r_shared if shared_real else rng.choice(args.n, args.m, replace=False)
            kgg, krr, kgr = kern[nm]
            fid_it[nm][it] = fid_fast(feat_g[nm][ig], feat_r[nm][ir])
            kid_it[nm][it] = kid_from_kernels(kgg[np.ix_(ig, ig)], krr[np.ix_(ir, ir)],
                                              kgr[np.ix_(ig, ir)])
        if (it + 1) % 500 == 0:
            el = time.time() - t0
            print(f"    {it + 1}/{args.iters}  ({el:.0f}s, ~{el / (it + 1) * (args.iters - it - 1):.0f}s left)",
                  end="\r")
    print()

    # --- csv
    with open(os.path.join(args.out, "bootstrap_iters.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["iter"] + [f"fid_{nm}" for nm in names] + [f"kid_{nm}" for nm in names])
        for it in range(args.iters):
            w.writerow([it] + [f"{fid_it[nm][it]:.6f}" for nm in names]
                       + [f"{kid_it[nm][it]:.8f}" for nm in names])

    # --- summary
    L = []
    L.append(f"FID / KID  |  Inception-v3 pool3 (pytorch-fid weights)  |  n={args.n} per set")
    L.append(f"Resampling: {args.iters} iterations, each draws m={args.m} generated + m={args.m} "
             f"real images WITHOUT replacement, seed={args.seed}")
    L.append("Real subset shared across checkpoints in each iteration (paired): "
             f"{'yes' if shared_real else 'no (different real folders)'}")
    L.append("KID = unbiased MMD^2, polynomial kernel (x.y/2048 + 1)^3; shown x1000")
    L.append("Note: FID is biased upward at small sample size -> subsample (m) FID > full (n) FID.")
    L.append("      Compare checkpoints at the same m; quote the full-n value as the point estimate.")
    L.append("")
    for nm, g, r in zip(names, args.gen, reals):
        L.append(f"=== step {nm} ===   gen: {g}   real: {r}")
        L.append(f"  FID  all n={args.n}: {fid_full[nm]:.3f}")
        L.append(f"  FID  subsample m={args.m}: {fmt(describe(fid_it[nm]))}")
        L.append(f"  KIDx1000 all n={args.n}: {kid_full[nm] * 1000:.4f}")
        L.append(f"  KIDx1000 subsample m={args.m}: {fmt(describe(kid_it[nm]), 1000, 4)}")
        L.append("")
    if k >= 2:
        for i in range(k):
            for j in range(i + 1, k):
                a, b = names[i], names[j]
                for lab, its, sc, nd in (("FID", fid_it, 1, 3), ("KIDx1000", kid_it, 1000, 4)):
                    d = its[b] - its[a]
                    L.append(f"=== {lab} difference: step {b} - step {a} (paired per iteration) ===")
                    L.append(f"  {fmt(describe(d), sc, nd)}")
                    L.append(f"  step {b} lower (closer to real) in {(d < 0).mean() * 100:.2f}% "
                             f"of iterations; step {a} lower in {(d > 0).mean() * 100:.2f}%")
                    L.append("")
    summary = "\n".join(L)
    with open(os.path.join(args.out, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(summary + "\n")
    print(summary)

    plot(os.path.join(args.out, "fid_kid_bootstrap.png"), names, fid_full, kid_full,
         fid_it, kid_it, args.m, args.n, args.iters)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
