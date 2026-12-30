"""Lineage evaluation metrics: nine-checkpoint three-generation family F1 (Fam9), CHOTA, and cycle statistics."""
from __future__ import annotations

from collections import Counter, defaultdict
from itertools import permutations
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix

from .io_ctc import discover_ctc_sequence, parse_track_file, read_tiff_any


DATASET_FRAME_DT_HOURS: Dict[str, float] = {
    "Fluo-N2DL-HeLa": 0.5,
    "PhC-C2DL-PSC": 1.0 / 6.0,
    "DIC-C2DH-HeLa": 1.0 / 6.0,
    "PhC-C2DH-U373": 0.25,
    "Fluo-C2DL-MSC": 1.0 / 3.0,
}


class EvalTree:
    """Canonical lineage tree collapsing single-successor continuation segments."""

    def __init__(self, trk_dict: Dict[int, Tuple[int, int, int]]):
        child_cnt = Counter(p for _a, _b, p in trk_dict.values() if p > 0 and p in trk_dict)
        self.root: Dict[int, int] = {}
        self.first: Dict[int, int] = {}
        self.last: Dict[int, int] = {}
        self.begin: Dict[int, int] = {}
        self.end: Dict[int, int] = {}
        self.kids: Dict[int, List[int]] = defaultdict(list)

        for tid, (a, b, p) in sorted(trk_dict.items(), key=lambda kv: (kv[1][0], kv[0])):
            u = self.root[p] if (p > 0 and p in trk_dict and child_cnt[p] == 1) else tid
            self.root[tid] = u
            if tid == u:
                self.first[u] = tid
                self.begin[u] = a
                if p > 0 and p in trk_dict:
                    self.kids[self.root[p]].append(u)
            self.last[u] = tid
            self.end[u] = b

        self.div: Dict[int, Tuple[int, int]] = {u: (ch[0], ch[1]) for u, ch in self.kids.items() if len(ch) == 2}
        self.fam: Set[int] = {u for u, (c1, c2) in self.div.items() if c1 in self.div and c2 in self.div}


def _max_bipartite_assign(adj: Dict[int, Set[int]]) -> Dict[int, int]:
    """Maximum-cardinality one-to-one bipartite matching."""
    left_nodes = sorted(k for k, vs in adj.items() if vs)
    right_nodes = sorted({v for vs in adj.values() for v in vs})
    if not left_nodes or not right_nodes:
        return {}
    r_idx = {v: j for j, v in enumerate(right_nodes)}
    cost = np.ones((len(left_nodes), len(right_nodes)), dtype=np.float64)
    for i, u in enumerate(left_nodes):
        for v in adj[u]:
            cost[i, r_idx[v]] = 0.0
    ri, ci = linear_sum_assignment(cost)
    return {left_nodes[i]: right_nodes[j] for i, j in zip(ri, ci) if cost[i, j] < 0.5}


def _merge_single_child_tracks(
    tracks: np.ndarray,
    frame_ids: List[List[int]],
    matched_ids: List[List[int]],
) -> Tuple[np.ndarray, List[List[int]], List[List[int]]]:
    """Canonical track merging for CHOTA (earliest subtrack supplies canonical ID and parent)."""
    if len(tracks) == 0:
        return tracks, frame_ids, matched_ids
    tracks_ord = tracks[np.argsort(tracks[:, 1], kind="stable")]
    rows = {int(k): [int(a), int(b), int(p)] for k, a, b, p in tracks_ord}
    ch_cnt = Counter(v[2] for v in rows.values() if v[2] > 0 and v[2] in rows)
    root_of: Dict[int, int] = {}
    merged: Dict[int, List[int]] = {}
    for k, a, b, p in tracks_ord:
        ki, ai, bi, pi = int(k), int(a), int(b), int(p)
        u = root_of[pi] if (pi in rows and ch_cnt[pi] == 1) else ki
        root_of[ki] = u
        if u == ki:
            par_u = root_of[pi] if pi in rows else 0
            merged[u] = [u, ai, bi, par_u]
        else:
            merged[u][2] = max(merged[u][2], bi)

    ordered_u = sorted(merged.keys(), key=lambda u: (merged[u][1], u))
    remap = {0: 0, **{u: idx + 1 for idx, u in enumerate(ordered_u)}}
    out_arr = np.asarray([[remap[u], merged[u][1], merged[u][2], remap[merged[u][3]]] for u in ordered_u], dtype=np.int64)
    f_out = [[remap[root_of[i]] for i in fr if i in root_of] for fr in frame_ids]
    m_out = [[remap[root_of.get(i, 0)] for i in fr] for fr in matched_ids]
    return out_arr, f_out, m_out


def compute_chota(
    gt_trk: Dict[int, Tuple[int, int, int]],
    pred_tracks: List[Tuple[int, int, int, int]],
    pred_tids: List[List[int]],
    raw_slot_all: List[Dict[int, int]],
) -> float:
    """Compute lineage-aware higher-order tracking accuracy CHOTA (in [0, 100])."""
    gt_arr = np.asarray([(k, *v) for k, v in gt_trk.items()], dtype=np.int64)
    pd_arr = np.asarray(pred_tracks, dtype=np.int64)
    if len(gt_arr) == 0 or len(pd_arr) == 0:
        return 0.0

    lt = [[] for _ in raw_slot_all]
    for k, a, b, _ in gt_arr:
        for t in range(int(a), int(b) + 1):
            if 0 <= t < len(lt):
                lt[t].append(int(k))

    mr = [sorted(v.keys()) for v in raw_slot_all]
    mc = [[int(ids[row[k]]) for k in sorted(row.keys())] for ids, row in zip(pred_tids, raw_slot_all)]

    rg, lg, mg = _merge_single_child_tracks(gt_arr, lt, mr)
    rp, lp, mp = _merge_single_child_tracks(pd_arr, pred_tids, mc)

    n_g, n_p = len(rg), len(rp)
    X = np.zeros((n_g + 1, n_p + 1), dtype=np.float64)
    for fg, fp, hit_g, hit_p in zip(lg, lp, mg, mp):
        matched_p_counts = Counter(hit_p)
        for g_id, p_id in zip(hit_g, hit_p):
            X[g_id, p_id] += 1.0
        for g_id in fg:
            if g_id not in hit_g:
                X[g_id, 0] += 1.0
        total_p = Counter(fp)
        for p_id, tot in total_p.items():
            rem = tot - matched_p_counts.get(p_id, 0)
            if rem > 0:
                X[0, p_id] += float(rem)

    def _relation_matrix(rows: np.ndarray) -> csr_matrix:
        n = len(rows)
        par = {int(i): int(p) for i, _a, _b, p in rows}
        ind, col = [], []
        for q in par:
            ind.append(q - 1)
            col.append(q - 1)
            p = par[q]
            while p:
                ind.extend([p - 1, q - 1])
                col.extend([q - 1, p - 1])
                p = par[p]
        return csr_matrix((np.ones(len(col)), (ind, col)), shape=(n, n))

    L = _relation_matrix(rg)
    R = _relation_matrix(rp)
    Y = csr_matrix(X[1:, 1:])
    i, j = Y.nonzero()
    if len(i) == 0 or X.sum() <= 0:
        return 0.0
    tpa = np.asarray((L @ Y @ R.T)[i, j]).ravel()
    union = (L @ X[1:, :].sum(axis=1))[i] + (R @ X[:, 1:].sum(axis=0))[j] - tpa
    val = float(np.sqrt((np.asarray(Y[i, j]).ravel() * tpa / np.maximum(union, 1e-12)).sum() / X.sum()))
    return 100.0 * val


def evaluate_lineage_against_ctc_gt(
    gt_tra_dir: Path | str,
    res_dir: Path | str,
    dt_hours: float = 1.0 / 6.0,
) -> Dict:
    """Evaluate Fam9 (three-generation family F1), CHOTA, division counts, and short-cycle counts."""
    gt_p = Path(gt_tra_dir)
    res_p = Path(res_dir)
    gt_trk = parse_track_file(gt_p / "man_track.txt")
    pr_trk = parse_track_file(res_p / "res_track.txt")

    mask_paths, _ = discover_ctc_sequence(res_p, prefix="mask")
    gt_paths, _ = discover_ctc_sequence(gt_p, prefix="man_track")
    gt_by_frame = {int(p.stem[len("man_track") :]): p for p in gt_paths}
    if not gt_trk or not pr_trk:
        raise ValueError("Both man_track.txt and res_track.txt must contain tracking records.")
    n_frames = len(mask_paths)
    if not set(range(n_frames)).intersection(gt_by_frame):
        raise ValueError("No common GT and prediction frames.")
    g_tr = EvalTree(gt_trk)
    p_tr = EvalTree(pr_trk)

    pred_tids: List[List[int]] = []
    raw_slot_all: List[Dict[int, int]] = [dict() for _ in range(n_frames)]
    unique_hits: List[Dict[int, int]] = [dict() for _ in range(n_frames)]
    all_hits: List[Dict[int, int]] = [dict() for _ in range(n_frames)]

    for t, mp_path in enumerate(mask_paths):
        mp = read_tiff_any(mp_path).astype(np.int32)
        present = sorted(int(v) for v in np.unique(mp) if v > 0)
        pred_tids.append(present)
        oid_to_slot = {oid: idx for idx, oid in enumerate(present)}

        if int(mp_path.stem[len("mask") :]) != t:
            raise ValueError(f"Expected contiguous prediction frames starting at 0, got {mp_path.name} at index {t}.")
        gp = gt_by_frame.get(t)
        if gp is None or not present:
            continue
        mg = read_tiff_any(gp).astype(np.int32).ravel()
        mp_flat = mp.ravel()
        g_pos = mg > 0
        if not np.any(g_pos):
            continue
        g_areas = np.bincount(mg[g_pos])
        g_ids = np.flatnonzero(g_areas > 0)
        both_fg = g_pos & (mp_flat > 0)
        if not np.any(both_fg):
            continue
        gt_slot = np.searchsorted(g_ids, mg[both_fg])
        pred_slot = np.searchsorted(present, mp_flat[both_fg])
        width = len(present)
        sub = np.bincount(gt_slot * width + pred_slot, minlength=len(g_ids) * width).reshape(len(g_ids), width)
        winner = sub.argmax(axis=1)
        best_oid = np.asarray(present)[winner]
        best_ov = sub[np.arange(len(g_ids)), winner]

        pid_cnt: Counter = Counter()
        pairs_t = []
        for idx_g, gid in enumerate(g_ids):
            oid = int(best_oid[idx_g])
            if oid in oid_to_slot and int(best_ov[idx_g]) * 2 > int(g_areas[gid]):
                raw_slot_all[t][int(gid)] = oid_to_slot[oid]
                pid_cnt[oid] += 1
                pairs_t.append((int(gid), oid))
        for gid, pid in pairs_t:
            p_root = p_tr.root.get(pid, pid)
            all_hits[t][gid] = p_root
            if pid_cnt[pid] == 1:
                unique_hits[t][gid] = p_root

    def _ids_at(group, u_id: int, offsets: Tuple[int, ...], at_end: bool) -> Set[int]:
        t0 = g_tr.end[u_id] if at_end else g_tr.begin[u_id]
        raw_id = g_tr.last[u_id] if at_end else g_tr.first[u_id]
        return {group[t0 + z].get(raw_id) for z in offsets if 0 <= t0 + z < n_frames} - {None}

    core_end = {i: _ids_at(all_hits, i, (-1, 0, 1), True) for i in g_tr.div}
    uniq_parents = {i: _ids_at(unique_hits, i, (-1, 0), True) for i in g_tr.div}
    uniq_births = {i: _ids_at(unique_hits, i, (0, 1, 2), False) for i in g_tr.begin}

    matches: Dict[int, Set[int]] = defaultdict(set)
    strict: Dict[int, Set[int]] = defaultdict(set)
    orient: Dict[Tuple[int, int], List[Tuple[int, int]]] = defaultdict(list)

    for m_gt, (a_gt, b_gt) in g_tr.div.items():
        for q_pr in core_end[m_gt] & set(p_tr.div.keys()):
            if abs(g_tr.end[m_gt] - p_tr.end[q_pr]) > 2:
                continue
            for u_pr, v_pr in permutations(p_tr.div[q_pr]):
                if q_pr in uniq_parents[m_gt] and u_pr in uniq_births.get(a_gt, set()) and v_pr in uniq_births.get(b_gt, set()):
                    matches[m_gt].add(q_pr)
                    orient[(m_gt, q_pr)].append((u_pr, v_pr))

    for m_gt in g_tr.fam:
        a_gt, b_gt = g_tr.div[m_gt]
        for q_pr in matches.get(m_gt, set()) & p_tr.fam:
            if any(u_pr in matches.get(a_gt, set()) and v_pr in matches.get(b_gt, set()) for u_pr, v_pr in orient[(m_gt, q_pr)]):
                strict[m_gt].add(q_pr)

    strict_assign = _max_bipartite_assign(strict)
    br_assign = _max_bipartite_assign(matches)

    p_child_cnt = Counter(p for _a, _b, p in pr_trk.values() if p > 0 and p in pr_trk)
    pr_raw_cyc = [
        float(b0 - a0 + 1) * dt_hours
        for tid, (a0, b0, par) in pr_trk.items()
        if par > 0 and par in pr_trk and p_child_cnt[par] >= 2 and p_child_cnt[tid] >= 2
    ]
    short_lt_1p5h = sum(1 for c in pr_raw_cyc if c < 1.5)

    n_gt_fam = len(g_tr.fam)
    n_pr_fam = len(p_tr.fam)
    n_tp_fam = len(strict_assign)
    fam9_f1 = (200.0 * n_tp_fam / (n_gt_fam + n_pr_fam)) if (n_gt_fam + n_pr_fam) > 0 else None

    pred_tracks_list = [(k, a, b, p) for k, (a, b, p) in sorted(pr_trk.items())]
    chota_val = compute_chota(gt_trk, pred_tracks_list, pred_tids, raw_slot_all)

    return {
        "Fam9": fam9_f1,
        "CHOTA": chota_val,
        "gt_families": n_gt_fam,
        "pred_families": n_pr_fam,
        "matched_families": n_tp_fam,
        "gt_divisions": len(g_tr.div),
        "pred_divisions": len(p_tr.div),
        "matched_divisions": len(br_assign),
        "pred_cycles": len(pr_raw_cyc),
        "short_cycles_lt_1p5h": short_lt_1p5h,
    }
