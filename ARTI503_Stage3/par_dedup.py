"""Parallel version of the Stage 1 pipeline (dedup.run_pipeline), Python multiprocessing.

Task division (same seven stages as Stage 1):
  Phase A  normalize + shingle + minhash   data-parallel over documents, dynamic chunks
  Phase B  lsh + candidates                 one task per band (32 bands), per-band pair sets
  Phase C  verify                           candidate pairs split into chunks, shingle sets in shared memory
  Phase D  cluster                          union-find, sequential (well under 1% of the time)

Synchronisation: no shared mutable state. Every worker returns private results that the
parent merges once per phase (the reduction pattern that won in Assignment 2). The output
(signature checksum, edge checksum, clusters) is identical to the sequential version.
"""
import os
import zlib
from multiprocessing import shared_memory
from time import perf_counter

import numpy as np

import dedup

DOC_CHUNK = 64          # documents per task in Phase A (dynamic scheduling)
PAIR_TASKS_PER_WORKER = 8

PHASES = ["minhash_phase", "lsh_phase", "verify_phase", "cluster_phase"]
PHASE_OF = {"normalize": "minhash_phase", "shingle": "minhash_phase", "minhash": "minhash_phase",
            "lsh": "lsh_phase", "candidates": "lsh_phase", "verify": "verify_phase", "cluster": "cluster_phase"}

_HASHER = None
_SHM = {}


def init_worker():
    global _HASHER
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    _HASHER = dedup.MinHasher()


def ping(_):
    return os.getpid()


# ---------------- Phase A ----------------
def task_docs(args):
    start, texts = args
    t0 = perf_counter()
    sets, sigs, ok = [], np.zeros((len(texts), _HASHER.num_perm), dtype=np.uint32), np.zeros(len(texts), dtype=bool)
    for k, text in enumerate(texts):
        arr = dedup.shingles(dedup.normalize(text))
        if arr.size:
            sigs[k] = _HASHER.signature(arr)
            ok[k] = True
        sets.append(arr)
    return start, sets, sigs, ok, perf_counter() - t0


# ---------------- Phase B ----------------
def task_band(args):
    band, valid, block, num = args
    t0 = perf_counter()
    raw = np.ascontiguousarray(block).tobytes()
    width = block.shape[1] * 4
    buckets = {}
    for pos, doc_id in enumerate(valid.tolist()):
        key = raw[pos * width:(pos + 1) * width]
        grp = buckets.get(key)
        if grp is None:
            buckets[key] = [doc_id]
        else:
            grp.append(doc_id)
    codes, max_bucket = [], 0
    for grp in buckets.values():
        size = len(grp)
        if size < 2:
            continue
        max_bucket = max(max_bucket, size)
        g = np.asarray(grp, dtype=np.int64)
        ia, ib = np.triu_indices(size, 1)
        codes.append(g[ia] * num + g[ib])
    out = np.unique(np.concatenate(codes)) if codes else np.empty(0, dtype=np.int64)
    return band, out, len(buckets), max_bucket, perf_counter() - t0


# ---------------- Phase C ----------------
def _attach(names):
    """Map the shared arrays of the current run; unmap the ones left from earlier runs."""
    for old in [n for n in _SHM if n not in names]:
        _SHM.pop(old).close()
    for n in names:
        if n not in _SHM:
            _SHM[n] = shared_memory.SharedMemory(name=n)
    return [_SHM[n] for n in names]


def task_pairs(args):
    flat_name, flat_size, off_name, off_size, num, codes = args
    t0 = perf_counter()
    shm_flat, shm_off = _attach((flat_name, off_name))
    flat = np.ndarray((flat_size,), dtype=np.uint32, buffer=shm_flat.buf)
    offs = np.ndarray((off_size,), dtype=np.int64, buffer=shm_off.buf)
    keep = np.zeros(codes.size, dtype=bool)
    thr = dedup.JACCARD_THRESHOLD
    for k, code in enumerate(codes.tolist()):
        a, b = divmod(code, num)
        sa = flat[offs[a]:offs[a + 1]]
        sb = flat[offs[b]:offs[b + 1]]
        inter = np.intersect1d(sa, sb, assume_unique=True).size
        union = sa.size + sb.size - inter
        if union and inter / union >= thr:
            keep[k] = True
    return codes[keep], perf_counter() - t0


def _split(arr, parts):
    parts = max(1, min(parts, arr.size))
    return [p for p in np.array_split(arr, parts) if p.size]


def run_parallel(docs, pool, workers):
    """Run the full pipeline on `docs` with an already started pool of `workers` processes."""
    num = len(docs)
    times = dict.fromkeys(PHASES, 0.0)
    busy = dict.fromkeys(PHASES, 0.0)
    start = perf_counter()

    # Phase A: normalize + shingle + minhash, dynamic chunks of DOC_CHUNK documents
    t0 = perf_counter()
    sets = [None] * num
    sigs = np.zeros((num, dedup.NUM_PERM), dtype=np.uint32)
    has_sig = np.zeros(num, dtype=bool)
    tasks = ((s, docs[s:s + DOC_CHUNK]) for s in range(0, num, DOC_CHUNK))
    for s, part_sets, part_sigs, part_ok, spent in pool.imap_unordered(task_docs, tasks):
        sets[s:s + len(part_sets)] = part_sets
        sigs[s:s + len(part_sets)] = part_sigs
        has_sig[s:s + len(part_sets)] = part_ok
        busy["minhash_phase"] += spent
    times["minhash_phase"] = perf_counter() - t0

    # Phase B: one task per band, merge the per-band pair sets once
    t0 = perf_counter()
    valid = np.flatnonzero(has_sig)
    rows = dedup.ROWS
    band_tasks = [(band, valid, sigs[valid, band * rows:(band + 1) * rows], num) for band in range(dedup.BANDS)]
    parts, num_buckets, max_bucket = [], 0, 0
    for band, codes, nb, mb, spent in pool.imap_unordered(task_band, band_tasks):
        parts.append(codes)
        num_buckets += nb
        max_bucket = max(max_bucket, mb)
        busy["lsh_phase"] += spent
    cand = np.unique(np.concatenate(parts)) if parts else np.empty(0, dtype=np.int64)
    times["lsh_phase"] = perf_counter() - t0

    # Phase C: verify candidate pairs, shingle sets shared through shared memory
    t0 = perf_counter()
    sizes = np.fromiter((a.size for a in sets), dtype=np.int64, count=num)
    offs = np.zeros(num + 1, dtype=np.int64)
    np.cumsum(sizes, out=offs[1:])
    flat_shm = shared_memory.SharedMemory(create=True, size=max(4, int(offs[-1]) * 4))
    off_shm = shared_memory.SharedMemory(create=True, size=offs.nbytes)
    try:
        flat = np.ndarray((int(offs[-1]),), dtype=np.uint32, buffer=flat_shm.buf)
        if num:
            flat[:] = np.concatenate(sets) if offs[-1] else flat
        np.ndarray(offs.shape, dtype=np.int64, buffer=off_shm.buf)[:] = offs
        chunks = _split(cand, workers * PAIR_TASKS_PER_WORKER)
        pair_tasks = [(flat_shm.name, int(offs[-1]), off_shm.name, offs.size, num, c) for c in chunks]
        kept = []
        for codes, spent in pool.imap(task_pairs, pair_tasks):
            kept.append(codes)
            busy["verify_phase"] += spent
        del flat
    finally:
        flat_shm.close(); flat_shm.unlink()
        off_shm.close(); off_shm.unlink()
    edge_codes = np.concatenate(kept) if kept else np.empty(0, dtype=np.int64)
    edges = np.stack(np.divmod(edge_codes, num), axis=1) if edge_codes.size else np.empty((0, 2), dtype=np.int64)
    times["verify_phase"] = perf_counter() - t0

    # Phase D: union-find, sequential
    t0 = perf_counter()
    uf = dedup.UnionFind(num)
    for a, b in edges.tolist():
        uf.union(a, b)
    groups = {}
    for doc_id in range(num):
        root = uf.find(doc_id)
        if uf.size[root] > 1:
            groups.setdefault(root, []).append(doc_id)
    clusters = sorted(groups.values())
    times["cluster_phase"] = perf_counter() - t0
    busy["cluster_phase"] = times["cluster_phase"]

    wall = perf_counter() - start
    edge_bytes = edges.astype(np.int64).tobytes() if edges.size else b""
    return {
        "times": times,
        "busy": busy,
        "total": sum(times.values()),
        "wall": wall,
        "clusters": clusters,
        "stats": {
            "docs": num,
            "empty_docs": int(num - has_sig.sum()),
            "shingles": int(offs[-1]),
            "buckets": num_buckets,
            "max_bucket": max_bucket,
            "candidates": int(cand.size),
            "verified_pairs": int(edges.shape[0]),
            "clusters": len(clusters),
            "docs_in_clusters": sum(len(g) for g in clusters),
            "sig_checksum": zlib.crc32(sigs.tobytes()),
            "edge_checksum": zlib.crc32(edge_bytes),
        },
    }


def seq_phases(times):
    """Group the 7 sequential stage times into the 4 parallel phases."""
    out = dict.fromkeys(PHASES, 0.0)
    for st, v in times.items():
        out[PHASE_OF[st]] += v
    return out
