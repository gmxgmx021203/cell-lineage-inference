"""Cell Tracking Challenge (CTC) sequence discovery, TIFF reading, and strict track/mask export."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import re
from typing import Dict, List, Tuple

import numpy as np


def read_tiff_any(path: Path | str) -> np.ndarray:
    """Read 8/16/32-bit TIFF frames using tifffile, OpenCV, or Pillow."""
    p = Path(path)
    try:
        import tifffile  # type: ignore

        return tifffile.imread(p)
    except Exception:
        pass
    try:
        import cv2  # type: ignore

        buf = np.fromfile(str(p), dtype=np.uint8)
        arr = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
        if arr is not None:
            return arr
    except Exception:
        pass
    from PIL import Image  # type: ignore

    with Image.open(p) as im:
        return np.array(im)


def write_tiff_uint(path: Path | str, arr: np.ndarray) -> None:
    """Write 8-bit or 16-bit single-channel TIFF using tifffile, OpenCV, or Pillow."""
    p = Path(path)
    try:
        import tifffile  # type: ignore

        tifffile.imwrite(p, arr)
        return
    except Exception:
        pass
    try:
        import cv2  # type: ignore

        ok, enc = cv2.imencode(".tif", arr)
        if ok:
            enc.tofile(str(p))
            return
    except Exception:
        pass
    from PIL import Image  # type: ignore

    Image.fromarray(arr).save(p, format="TIFF")


def discover_ctc_sequence(seq_dir: Path | str, prefix: str = "t") -> Tuple[List[Path], int]:
    """Return sorted frame paths (`t000.tif` or `mask000.tif`) and zero-padding width."""
    seq_p = Path(seq_dir)
    tifs = sorted(seq_p.glob(f"{prefix}[0-9]*.tif"))
    if not tifs:
        raise FileNotFoundError(f"No {prefix}*.tif frames found in {seq_p}")
    m = re.match(rf"^{re.escape(prefix)}(\d+)\.tif$", tifs[0].name)
    digits = len(m.group(1)) if m else 3
    return tifs, digits


def load_ctc_raw_movie(seq_dir: Path | str) -> Tuple[List[np.ndarray], int]:
    """Load grayscale microscopy frames `t*.tif` as float32 arrays."""
    tifs, digits = discover_ctc_sequence(seq_dir, prefix="t")
    frames = [read_tiff_any(p).astype(np.float32) for p in tifs]
    return frames, digits


def load_ctc_masks(mask_dir: Path | str, prefix: str = "mask") -> Tuple[List[np.ndarray], int]:
    """Load frozen instance segmentation masks `mask*.tif` as int32 arrays."""
    tifs, digits = discover_ctc_sequence(mask_dir, prefix=prefix)
    masks = [read_tiff_any(p).astype(np.int32) for p in tifs]
    return masks, digits


def parse_track_file(txt_path: Path | str) -> Dict[int, Tuple[int, int, int]]:
    """Parse CTC `res_track.txt` or `man_track.txt` lines (`L B E P`)."""
    p = Path(txt_path)
    out: Dict[int, Tuple[int, int, int]] = {}
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) >= 4:
            lid, b, e, par = map(int, parts[:4])
            out[lid] = (b, e, par)
    return out


def load_external_ctc_tracks(res_dir: Path | str) -> Dict:
    """Load an external tracker's CTC `RES` directory (`mask*.tif` + `res_track.txt`) into compact slots."""
    res_p = Path(res_dir)
    masks, digits = load_ctc_masks(res_p, prefix="mask")
    trk_dict = parse_track_file(res_p / "res_track.txt")
    tids_per_frame: List[List[int]] = []
    for m in masks:
        present = sorted(int(v) for v in np.unique(m) if v > 0)
        tids_per_frame.append(present)
    tracks = [(int(k), int(b), int(e), int(par)) for k, (b, e, par) in sorted(trk_dict.items())]
    return {
        "folder": str(res_p),
        "digits": digits,
        "masks": masks,
        "rec": {"tracks": tracks, "tids": tids_per_frame},
    }


def export_ctc_results(
    masks: List[np.ndarray],
    tracks: List[Tuple[int, int, int, int]],
    out_dir: Path | str,
    digits: int = 3,
) -> None:
    """Export masks and lineage table in strict Cell Tracking Challenge (`mask*.tif` + `res_track.txt`) format."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    for old in out_p.glob("mask*.tif"):
        old.unlink()
    res_txt = out_p / "res_track.txt"
    if res_txt.exists():
        res_txt.unlink()

    n_frames = len(masks)
    clean_masks = [np.asarray(m, dtype=np.int32).copy() for m in masks]
    orig_parent = {int(tid): int(pid) for tid, _b, _e, pid in tracks}

    appearances: Dict[int, List[int]] = defaultdict(list)
    for t in range(n_frames):
        for lid in np.unique(clean_masks[t]):
            if lid > 0:
                appearances[int(lid)].append(t)

    next_new_id = 1
    seg_records: List[Dict] = []
    sorted_orig = sorted(appearances.keys(), key=lambda k: (appearances[k][0], k))
    remap_per_frame: List[Dict[int, int]] = [dict() for _ in range(n_frames)]

    for oid in sorted_orig:
        ts = sorted(appearances[oid])
        runs: List[List[int]] = []
        for t in ts:
            if not runs or t != runs[-1][-1] + 1:
                runs.append([t])
            else:
                runs[-1].append(t)

        prev_seg_new_id = 0
        for s_idx, run in enumerate(runs):
            nid = next_new_id
            next_new_id += 1
            b_t, e_t = run[0], run[-1]
            for t in run:
                remap_per_frame[t][oid] = nid
            seg_records.append({
                "nid": nid,
                "oid": oid,
                "s_idx": s_idx,
                "B": b_t,
                "E": e_t,
                "prev_seg_nid": prev_seg_new_id,
            })
            prev_seg_new_id = nid

    nid_info = {r["nid"]: r for r in seg_records}
    oid_segs: Dict[int, List[Dict]] = defaultdict(list)
    for r in seg_records:
        oid_segs[r["oid"]].append(r)

    final_tracks: List[Tuple[int, int, int, int]] = []
    for r in seg_records:
        nid = r["nid"]
        b_t, e_t = r["B"], r["E"]
        if r["s_idx"] > 0:
            pid = r["prev_seg_nid"]
        else:
            op = orig_parent.get(r["oid"], 0)
            pid = 0
            if op > 0 and op in oid_segs:
                cand = [sr["nid"] for sr in oid_segs[op] if sr["E"] < b_t]
                if cand:
                    pid = cand[-1]
        if pid > 0 and nid_info[pid]["E"] >= b_t:
            pid = 0
        final_tracks.append((nid, b_t, e_t, pid))

    for t in range(n_frames):
        m_in = clean_masks[t]
        max_id = int(m_in.max()) if m_in.size > 0 else 0
        lut = np.zeros((max_id + 1,), dtype=np.uint16)
        for oid, nid in remap_per_frame[t].items():
            if 0 < oid <= max_id:
                lut[oid] = np.uint16(nid)
        write_tiff_uint(out_p / f"mask{t:0{digits}d}.tif", lut[m_in])

    lines = [f"{nid} {b_t} {e_t} {pid}\n" for nid, b_t, e_t, pid in sorted(final_tracks)]
    res_txt.write_text("".join(lines), encoding="utf-8")
