import sys; sys.path.insert(0, "/tmp/kits/yug-monsoon-kit")
import numpy as np, xarray as xr
from monsoon_r1 import scoring as S
ds = xr.open_dataset(sys.argv[1]); X = ds["data"].values.astype("f4"); t = ds["time"].values
doy = ds["time"].dt.dayofyear.values; yr = ds["time"].dt.year.values
std = np.array([13.46, 7.55, 2.90, 2.43, 619.0, 20.49], "f4")
tr = yr <= 2019
clim = np.zeros((366,6,32,36),"f4")
for d in range(1,367):
    m = tr & (np.abs(((doy-d+183)%366)-183) <= 7); clim[d-1] = X[m].mean(0)
C = clim[doy-1]
# lag-k anomaly autocorrelation per channel/cell (fit on train) for damped persistence
A = X - C
rng = np.random.default_rng(0)
val_idx = np.where(yr >= 2020)[0]; val_idx = val_idx[(val_idx >= 2) & (val_idx + 8 < len(X))]
starts = rng.choice(val_idx, 60, replace=False)
leads = [1,4,8]
alpha = {}
tri = np.where(tr)[0]; tri = tri[tri+8 < len(X)]
for k in leads:
    a0, a1 = A[tri], A[tri+k]
    alpha[k] = (a0*a1).mean(0) / np.maximum((a0*a0).mean(0), 1e-9)
res = {"pers":[], "clim":[], "damp":[]}; csis = {"pers":[], "clim":[], "damp":[]}; vr = []
for s in starts:
    true = np.stack([X[s+k] for k in leads]); pers = np.stack([X[s]]*3); cl = np.stack([C[s+k] for k in leads])
    damp = np.stack([C[s+k] + alpha[k]*A[s] for k in leads]); damp[:,1] = np.maximum(damp[:,1], 0)
    for name, p in [("pers",pers),("clim",cl),("damp",damp)]:
        sk = S.skill_vs_best_ref(p, true, pers, cl); res[name].append(np.nanmean(sk["ss"]))
        csis[name].append(S.csi(p[:,1], true[:,1]))
    vr.append(S.variance_ratio(damp[2], true[2]))
print("mean SS vs best ref (need 0.12 for full 30):", {k: round(float(np.mean(v)),3) for k,v in res.items()})
cp, cc, cd = map(np.array, (csis["pers"], csis["clim"], csis["damp"]))
print("CSI@10mm pers/clim/damp:", np.nanmean(cp).round(3), np.nanmean(cc).round(3), np.nanmean(cd).round(3))
print("damp CSI skill:", np.nanmean([S.csi_skill(a,b,c) for a,b,c in zip(cd,cp,cc)]).round(3))
print("day-8 variance ratio (damped) per channel:", np.nanmean(vr,0).round(2))
# per-lead per-channel RMSE of refs
for k_i,k in enumerate(leads):
    tr_ = np.stack([X[s+k] for s in starts]); rp = S.rmse_lat(np.stack([X[s] for s in starts]), tr_); rc = S.rmse_lat(np.stack([C[s+k] for s in starts]), tr_)
    print(f"lead {k}: pers/std", (rp/std).round(2), " clim/std", (rc/std).round(2))
