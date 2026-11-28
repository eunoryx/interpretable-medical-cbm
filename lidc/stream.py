"""LIDC streaming: download one patient's CT series from TCIA, crop every nodule cluster, delete the DICOMs.
Step 1 runs it for ONE patient only (crop test). Rules in config.LIDC.

    python -m lidc.stream --patient LIDC-IDRI-XXXX [--keep-dicom]
"""
import argparse
import json
import shutil
import time
import zipfile

import numpy as np
import pandas as pd
import pydicom
import requests
from PIL import Image

import config as C

L = C.LIDC
DATA = L["results"] / "data"
API = "https://services.cancerimagingarchive.net/nbia-api/services/v1/getImage"


def free_gb():
    return shutil.disk_usage(__file__).free / 1e9


def download_series(uid, dst):
    if free_gb() < L["min_free_gb_c"]:
        raise SystemExit(f"C: below {L['min_free_gb_c']} GB free - aborting")
    dst.mkdir(parents=True, exist_ok=True)
    zp = dst / "series.zip"
    t0, n = time.time(), 0
    with requests.get(API, params={"SeriesInstanceUID": uid}, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(zp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk); n += len(chunk)
    dt = time.time() - t0
    with zipfile.ZipFile(zp) as z:
        for i in z.infolist():
            name = i.filename.replace("\\", "/").split("/")[-1]
            if i.is_dir() or not name.lower().endswith(".dcm") or ".." in name:
                continue
            with z.open(i) as s, open(dst / name, "wb") as f:
                f.write(s.read())
    zp.unlink()
    return n, dt


def load_volume(folder, series_uid):
    ds = [pydicom.dcmread(p) for p in folder.glob("*.dcm")]
    ds = [d for d in ds if d.SeriesInstanceUID == series_uid and hasattr(d, "ImagePositionPatient")]
    ds.sort(key=lambda d: float(d.ImagePositionPatient[2]))
    vol = np.stack([d.pixel_array.astype(np.float32) * float(d.RescaleSlope) + float(d.RescaleIntercept) for d in ds])
    z = np.array([float(d.ImagePositionPatient[2]) for d in ds])
    sp = [float(v) for v in ds[0].PixelSpacing]
    info = {"manufacturer": str(getattr(ds[0], "Manufacturer", "")), "model": str(getattr(ds[0], "ManufacturerModelName", "")),
            "slice_thickness": float(getattr(ds[0], "SliceThickness", np.nan)), "n_slices": len(ds),
            "kvp": float(getattr(ds[0], "KVP", np.nan)), "kernel": str(getattr(ds[0], "ConvolutionKernel", ""))}
    return vol, z, sp, info


def crop(vol, z, spacing, row, col, zc):
    k = int(np.argmin(np.abs(z - zc)))
    half_r, half_c = L["crop_mm"] / 2 / spacing[0], L["crop_mm"] / 2 / spacing[1]
    r0, r1 = int(round(row - half_r)), int(round(row + half_r))
    c0, c1 = int(round(col - half_c)), int(round(col + half_c))
    chans = []
    for off in L["slice_offsets"]:
        kk = int(np.clip(k + off, 0, len(z) - 1))
        sl = np.full((r1 - r0, c1 - c0), -1000.0, np.float32)
        rr0, rr1, cc0, cc1 = max(r0, 0), min(r1, vol.shape[1]), max(c0, 0), min(c1, vol.shape[2])
        sl[rr0 - r0:rr1 - r0, cc0 - c0:cc1 - c0] = vol[kk, rr0:rr1, cc0:cc1]
        lo, hi = L["hu_window"]
        sl = np.clip((sl - lo) / (hi - lo), 0, 1)
        chans.append(np.asarray(Image.fromarray(sl).resize((L["img_size"], L["img_size"]), Image.BILINEAR)))
    return np.stack(chans).astype(np.float16), k


def run_patient(pid, keep_dicom=False):
    nod = pd.read_csv(DATA / "nodules_all_clusters.csv")
    nod = nod[nod.patient_id == pid]
    series = pd.DataFrame(json.load(open(DATA / "tcia_ct_series.json")))
    series = series[series.PatientID == pid]
    out = L["crops"] / pid
    out.mkdir(parents=True, exist_ok=True)
    rows, log = [], {"patient": pid, "series": []}
    for s in series.itertuples():
        dst = L["root"] / "dicom" / pid / s.SeriesInstanceUID
        n, dt = download_series(s.SeriesInstanceUID, dst)
        vol, z, sp, info = load_volume(dst, s.SeriesInstanceUID)
        log["series"].append({"uid": s.SeriesInstanceUID, "bytes_zip": n, "seconds": dt, "MBps": n / 1e6 / dt,
                              "tcia_FileSize": int(s.FileSize), **info})
        for r in nod[nod.series_uid == s.SeriesInstanceUID].itertuples():
            x, k = crop(vol, z, sp, r.centroid_row, r.centroid_col, r.centroid_z_mm)
            f = out / f"{pid}_s{s.SeriesNumber}_n{r.nodule}.npy"
            np.save(f, x)
            assert np.isfinite(x.astype(np.float32)).all() and x.shape == (3, L["img_size"], L["img_size"])
            rows.append({"patient_id": pid, "series_uid": s.SeriesInstanceUID, "nodule": r.nodule, "file": f.name,
                         "slice_index": k, "slice_z": float(z[k]), "z_gap_mm": float(abs(z[k] - r.centroid_z_mm)),
                         **info})
        if not keep_dicom:
            shutil.rmtree(dst)
    return pd.DataFrame(rows), log


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--patient", required=True)
    ap.add_argument("--keep-dicom", action="store_true")
    a = ap.parse_args()
    df, log = run_patient(a.patient, a.keep_dicom)
    df.to_csv(DATA / f"croptest_{a.patient}.csv", index=False)
    json.dump(log, open(DATA / f"croptest_{a.patient}.json", "w"), indent=1, default=str)
    print(df.to_string(index=False)); print(json.dumps(log, indent=1, default=str))
