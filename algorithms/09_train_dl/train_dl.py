#!/usr/bin/env python
"""Deep-learning trainer on the monthly cubes: a compact UNet regressor that
maps the per-hour feature stack -> surface NO2, with the loss masked to
station pixels (aqs_no2 is NaN elsewhere).

Device-agnostic (CUDA if present, else CPU). No GPU queue exists in your org
today, so default settings target maap-dps-worker-32vcpu-64gb: patch-based
sampling (128x128 patches centered on station pixels) keeps CPU training
tractable. The same script runs unchanged if a GPU queue appears.

Args:
  --cubes-dir      dir/prefix containing cube_YYYYMM.zarr stores
  --months         comma list YYYYMM to train on (val = --val-months)
  --epochs --batch-size --patch --lr
Output: dl_model.pt, dl_metrics.json, training_log.csv
"""
import argparse, glob, json, os, sys
import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

STATIC_VARS = ["road_density", "imperv"]
SKIP = {"aqs_no2", "station_mask", "main_data_quality_flag",
        "ground_pixel_quality_flag"}


def open_any(path):
    if path.startswith("s3://"):
        import s3fs
        return xr.open_zarr(s3fs.S3FileSystem().get_mapper(path))
    return xr.open_zarr(path)


class PatchDataset:
    """Samples (C,H,W) patches centered on random station pixels/hours."""
    def __init__(self, cubes, patch=128, samples_per_epoch=4000):
        self.cubes, self.patch, self.n = cubes, patch, samples_per_epoch
        self.feats = None
        self.index = []
        for k, ds in cubes.items():
            m = ds["station_mask"].values
            ys, xs = np.where(m == 1)
            self.index.append((k, ys, xs, ds.sizes["time"]))
            if self.feats is None:
                self.feats = [v for v in ds.data_vars
                              if v not in SKIP and "time" in ds[v].dims] + STATIC_VARS
        self.rng = np.random.default_rng(42)

    def __len__(self):
        return self.n

    def sample(self):
        k, ys, xs, nt = self.index[self.rng.integers(len(self.index))]
        ds = self.cubes[k]
        i = self.rng.integers(len(ys))
        t = int(self.rng.integers(nt))
        h = self.patch // 2
        y0 = int(np.clip(ys[i] - h, 0, ds.sizes["latitude"] - self.patch))
        x0 = int(np.clip(xs[i] - h, 0, ds.sizes["longitude"] - self.patch))
        sl = dict(latitude=slice(y0, y0 + self.patch),
                  longitude=slice(x0, x0 + self.patch))
        chans = []
        for v in self.feats:
            arr = (ds[v].isel(time=t, **sl) if "time" in ds[v].dims
                   else ds[v].isel(**sl)).values.astype("float32")
            chans.append(np.nan_to_num(arr, nan=0.0))
        x = np.stack(chans)
        y = ds["aqs_no2"].isel(time=t, **sl).values.astype("float32")
        m = np.isfinite(y).astype("float32")
        return x, np.nan_to_num(y, nan=0.0), m


def build_unet(in_ch):
    import torch.nn as nn
    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o),
                             nn.ReLU(), nn.Conv2d(o, o, 3, padding=1),
                             nn.BatchNorm2d(o), nn.ReLU())
    class UNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.e1, self.e2, self.e3 = block(in_ch, 32), block(32, 64), block(64, 128)
            self.pool = nn.MaxPool2d(2)
            self.up2 = nn.ConvTranspose2d(128, 64, 2, 2)
            self.d2 = block(128, 64)
            self.up1 = nn.ConvTranspose2d(64, 32, 2, 2)
            self.d1 = block(64, 32)
            self.head = nn.Conv2d(32, 1, 1)
        def forward(self, x):
            import torch
            e1 = self.e1(x); e2 = self.e2(self.pool(e1)); e3 = self.e3(self.pool(e2))
            d2 = self.d2(torch.cat([self.up2(e3), e2], 1))
            d1 = self.d1(torch.cat([self.up1(d2), e1], 1))
            return self.head(d1).squeeze(1)
    return UNet()


def main():
    import torch
    p = argparse.ArgumentParser()
    p.add_argument("--cubes-dir", required=True)
    p.add_argument("--months", required=True)
    p.add_argument("--val-months", required=True)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--patch", type=int, default=128)
    p.add_argument("--samples-per-epoch", type=int, default=4000)
    p.add_argument("--lr", type=float, default=1e-3)
    a = p.parse_args()
    os.makedirs("output", exist_ok=True)

    def load(months):
        out = {}
        for m in months.split(","):
            path = os.path.join(a.cubes_dir, f"cube_{m}.zarr")
            out[m] = open_any(path)
        return out

    train_ds = PatchDataset(load(a.months), a.patch, a.samples_per_epoch)
    val_ds = PatchDataset(load(a.val_months), a.patch, max(500, a.samples_per_epoch // 8))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", dev, "| channels:", len(train_ds.feats))
    model = build_unet(len(train_ds.feats)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)

    def run_epoch(ds, train=True):
        model.train(train)
        losses = []
        steps = len(ds) // a.batch_size
        for _ in range(steps):
            xb, yb, mb = zip(*[ds.sample() for _ in range(a.batch_size)])
            x = torch.tensor(np.stack(xb), device=dev)
            y = torch.tensor(np.stack(yb), device=dev)
            m = torch.tensor(np.stack(mb), device=dev)
            with torch.set_grad_enabled(train):
                yh = model(x)
                loss = ((yh - y) ** 2 * m).sum() / m.sum().clamp(min=1)
                if train:
                    opt.zero_grad(); loss.backward(); opt.step()
            losses.append(float(loss))
        return float(np.mean(losses))

    log, best = [], np.inf
    for ep in range(a.epochs):
        tr = run_epoch(train_ds, True)
        va = run_epoch(val_ds, False)
        log.append(dict(epoch=ep, train_mse=tr, val_mse=va))
        print(f"epoch {ep}: train {tr:.3f}  val {va:.3f}", flush=True)
        if va < best:
            best = va
            torch.save({"state_dict": model.state_dict(),
                        "features": train_ds.feats, "patch": a.patch},
                       "output/dl_model.pt")
    pd.DataFrame(log).to_csv("output/training_log.csv", index=False)
    json.dump(dict(best_val_mse=best, best_val_rmse=float(np.sqrt(best))),
              open("output/dl_metrics.json", "w"), indent=2)
    print("best val RMSE:", np.sqrt(best))


if __name__ == "__main__":
    main()
