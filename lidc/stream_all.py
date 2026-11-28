"""Stream ALL LIDC-IDRI patients (config.LIDC decisions of 2026-11-23): batches of 8 patients, 8 parallel series
downloads, crop every annotation cluster, verify, delete the DICOMs, append to the resume log. Rerunning skips
finished patients. CPU only.

    python -m lidc.stream_all

Outputs: datasets/LIDC/crops/<patient>/<patient>_<series#>_n<k>.npy (float16, 3 x 224 x 224),
results/lidc/data/crops_meta.csv (one row per crop), stream_done.jsonl (resume log), stream_free_space.csv,
stream_errors.jsonl. Patients whose pylidc clustering failed (cluster_failed_new.json) are skipped pending a
user decision.
"""
import json
import shutil
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pydicom
import requests
from PIL import Image

import config as C

L = C.LIDC
DATA = L["results"] / "data"
API = "https://services.cancerimagingarchive.net/nbia-api/services/v1/getImage"
DONE, FREE, ERR, META = DATA / "stream_done.jsonl", DATA / "stream_free_space.csv", DATA / "stream_errors.jsonl", DATA / "crops_meta.csv"


def free_gb():
    return shutil.disk_usage(__file__).free / 1e9


def log_free(batch_i, note=""):
    new = not FREE.exists()
    with open(FREE, "a") as f:
        if new:
            f.write("time,batch,free_gb,note\n")
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')},{batch_i},{free_gb():.2f},{note}\n")


def guard():
    if free_gb() < L["min_free_gb_c"]:
        log_free(-1, "ABORT below guard")
        raise SystemExit(f"C: below {L['min_free_gb_c']} GB free - aborting (resume later)")


def download(uid, dst, tries=3):
    for t in range(tries):
        try:
            dst.mkdir(parents=True, exist_ok=True)
            zp = dst / "series.zip"
            n, t0 = 0, time.time()
            with requests.get(API, params={"SeriesInstanceUID": uid}, stream=True, timeout=300) as r:
                if r.status_code != 200:
                    raise RuntimeError(f"HTTP {r.status_code}")
                with open(zp, "wb") as f:
                    for ch in r.iter_content(1 << 20):
                        f.write(ch); n += len(ch)
            with zipfile.ZipFile(zp) as z:
                for i in z.infolist():
                    name = i.filename.replace("\\", "/").split("/")[-1]
                    if i.is_dir() or not name.lower().endswith(".dcm") or ".." in name:
                        continue
                    with z.open(i) as s, open(dst / name, "wb") as f:
                        f.write(s.read())
            zp.unlink()
            return {"uid": uid, "ok": True, "bytes": n, "sec": time.time() - t0}
        except Exception as e:
            err = repr(e)[:300]
            time.sleep(10 * (t + 1))
    return {"uid": uid, "ok": False, "err": err}


def load_volume(folder, uid):
    ds = []
    for p in folder.glob("*.dcm"):
        d = pydicom.dcmread(p)
        if getattr(d, "SeriesInstanceUID", None) == uid and hasattr(d, "ImagePositionPatient") and hasattr(d, "pixel_array"):
            ds.append(d)
    ds.sort(key=lambda d: float(d.ImagePositionPatient[2]))
    z = np.array([float(d.ImagePositionPatient[2]) for d in ds])
    keep = np.concatenate([[True], np.diff(z) > 1e-3])               # drop duplicate z positions
    ds, z = [d for d, k in zip(ds, keep) if k], z[keep]
    vol = np.stack([d.pixel_array.astype(np.float32) * float(getattr(d, "RescaleSlope", 1)) + float(getattr(d, "RescaleIntercept", 0)) for d in ds])
    info = {"manufacturer": str(getattr(ds[0], "Manufacturer", "")), "model": str(getattr(ds[0], "ManufacturerModelName", "")),
            "slice_thickness_dcm": float(getattr(ds[0], "SliceThickness", np.nan) or np.nan),
            "z_spacing_median": float(np.median(np.diff(z))) if len(z) > 1 else np.nan, "n_slices": len(ds),
            "kvp": float(getattr(ds[0], "KVP", np.nan) or np.nan), "kernel": str(getattr(ds[0], "ConvolutionKernel", ""))}
    return vol, z, [float(v) for v in ds[0].PixelSpacing], info


def crop(vol, z, sp, row, col, zc):
    k0 = int(np.argmin(np.abs(z - zc)))
    hr, hc = L["crop_mm"] / 2 / sp[0], L["crop_mm"] / 2 / sp[1]
    r0, r1, c0, c1 = int(round(row - hr)), int(round(row + hr)), int(round(col - hc)), int(round(col + hc))
    lo, hi = L["hu_window"]
    chans, ks, flag = [], [], False
    for off in L["slice_offsets_mm"]:
        target = z[k0] + off
        k = int(np.argmin(np.abs(z - target)))
        if off != 0 and (k == k0 or abs(z[k] - target) > L["slice_flag_tol_mm"]):
            flag = True
        sl = np.full((r1 - r0, c1 - c0), -1000.0, np.float32)
        a0, a1, b0, b1 = max(r0, 0), min(r1, vol.shape[1]), max(c0, 0), min(c1, vol.shape[2])
        sl[a0 - r0:a1 - r0, b0 - c0:b1 - c0] = vol[k, a0:a1, b0:b1]
        sl = np.clip((sl - lo) / (hi - lo), 0, 1)
        chans.append(np.asarray(Image.fromarray(sl).resize((L["img_size"], L["img_size"]), Image.BILINEAR)))
        ks.append(k)
    return np.stack(chans).astype(np.float16), ks, [float(z[k]) for k in ks], flag


def main():
    order = json.load(open(DATA / "order_all.json"))
    failed = set(json.load(open(DATA / "cluster_failed_new.json")))
    nod = pd.read_csv(DATA / "nodules.csv")
    series = pd.DataFrame(json.load(open(DATA / "tcia_ct_series.json")))
    done = {json.loads(l)["patient"] for l in open(DONE)} if DONE.exists() else set()
    todo = [p for p in order if p not in done and p not in failed]
    print(f"patients to process: {len(todo)} (done {len(done)}, skipped pending decision {len(failed)})", flush=True)
    log_free(0, "start")
    batches = [todo[i:i + L["batch_patients_all"]] for i in range(0, len(todo), L["batch_patients_all"])]
    for bi, batch in enumerate(batches, 1):
        guard()
        jobs = [(p, s.SeriesInstanceUID, s.SeriesNumber) for p in batch for s in series[series.PatientID == p].itertuples()]
        with ThreadPoolExecutor(L["parallel_connections"]) as ex:
            res = list(ex.map(lambda j: (j, download(j[1], L["root"] / "dicom" / j[0] / j[1])), jobs))
        bad_p = set()
        for (p, uid, _), r in res:
            if not r["ok"]:
                bad_p.add(p)
                with open(ERR, "a") as f:
                    f.write(json.dumps({"patient": p, "uid": uid, "stage": "download", "err": r["err"]}) + "\n")
        rows = []
        for (p, uid, snum), r in res:
            if p in bad_p:
                continue
            d = L["root"] / "dicom" / p / uid
            try:
                vol, z, sp, info = load_volume(d, uid)
                for n in nod[(nod.patient_id == p) & (nod.series_uid == uid)].itertuples():
                    x, ks, zs, flag = crop(vol, z, sp, n.centroid_row, n.centroid_col, n.centroid_z_mm)
                    assert x.shape == (3, L["img_size"], L["img_size"]) and np.isfinite(x.astype(np.float32)).all()
                    out = L["crops"] / p
                    out.mkdir(parents=True, exist_ok=True)
                    f = out / f"{p}_{snum}_n{n.nodule}.npy"
                    np.save(f, x)
                    rows.append({"patient_id": p, "series_uid": uid, "nodule": n.nodule, "file": str(f.relative_to(L["crops"])),
                                 "split": n.split, "included": n.included, "slice_idx": json.dumps(ks), "slice_z": json.dumps(zs),
                                 "centroid_z_mm": n.centroid_z_mm, "z_gap_centre_mm": abs(zs[1] - n.centroid_z_mm),
                                 "slice_flag": flag, "download_MB": r["bytes"] / 1e6, **info})
            except Exception as e:
                bad_p.add(p)
                with open(ERR, "a") as f:
                    f.write(json.dumps({"patient": p, "uid": uid, "stage": "crop", "err": repr(e)[:300]}) + "\n")
            finally:
                shutil.rmtree(d, ignore_errors=True)
        if rows:
            pd.DataFrame(rows).to_csv(META, mode="a", header=not META.exists(), index=False)
        with open(DONE, "a") as f:
            for p in batch:
                if p not in bad_p:
                    f.write(json.dumps({"patient": p, "n_crops": sum(r_["patient_id"] == p for r_ in rows),
                                        "time": time.strftime("%H:%M:%S")}) + "\n")
        for p in batch:
            shutil.rmtree(L["root"] / "dicom" / p, ignore_errors=True)
        print(f"batch {bi}/{len(batches)}: {len(batch)} patients, {len(rows)} crops, errors {len(bad_p)}, "
              f"free {free_gb():.1f} GB", flush=True)
        if bi % L["free_space_log_every_batches"] == 0:
            log_free(bi, "every 20 batches")
    log_free(len(batches), "end")
    print("STREAM DONE")


if __name__ == "__main__":
    main()
