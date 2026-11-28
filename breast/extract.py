"""Safe extraction of the downloaded archives (untrusted): only image/csv files, flat basenames, no paths.

    python -m breast.extract breast     # BrEaST zip -> datasets/BrEaST/
    python -m breast.extract busbra     # BUSBRA.zip -> datasets/BUS-BRA/ (keeps one subfolder level)
"""
import re
import sys
import zipfile
from pathlib import Path, PurePosixPath

import config as C

B = C.BREAST
OK_EXT = {".png", ".csv", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".txt"}
SAFE = re.compile(r"^[A-Za-z0-9._\- ]+$")


def extract(zip_path, out_dir: Path, keep_dirs=False):
    out_dir.mkdir(parents=True, exist_ok=True)
    n, skipped = 0, []
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            p = PurePosixPath(info.filename.replace("\\", "/"))
            if p.suffix.lower() not in OK_EXT or any(part in ("..", "") for part in p.parts) or p.name.startswith("."):
                skipped.append(info.filename)
                continue
            parts = [s for s in p.parts if not s.startswith("__MACOSX")]
            if len(parts) != len(p.parts) or not all(SAFE.match(s) for s in parts):
                skipped.append(info.filename)
                continue
            rel = Path(*parts[1:]) if keep_dirs and len(parts) > 1 else Path(parts[-1])
            dst = (out_dir / rel).resolve()
            assert out_dir.resolve() in dst.parents, dst
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists() and dst.stat().st_size == info.file_size:
                n += 1
                continue
            with z.open(info) as src, open(dst, "wb") as f:
                f.write(src.read())
            n += 1
    print(f"{zip_path.name}: extracted {n} files -> {out_dir}; skipped {len(skipped)}"
          + (f" (e.g. {skipped[:5]})" if skipped else ""))


if __name__ == "__main__":
    which = sys.argv[1]
    if which == "breast":
        extract(B["zip"], B["root"])
    elif which == "busbra":
        extract(B["busbra_zip"], B["busbra_root"], keep_dirs=True)
    else:
        raise SystemExit("breast | busbra")
