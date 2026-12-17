"""ARTI 503 Project Stage 3 - parallel benchmark (group 9MA2G2).

Runs the Stage 1 sequential pipeline and the parallel pipeline (par_dedup.py) on the same data,
for several input sizes and worker counts, checks that every parallel run gives exactly the
sequential result, and writes RESULTS_S3_<name>.json / .txt in results/.

Usage:  python run_s3.py --name YourName  [--data path/to/data] [--quick]
"""
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import datetime
import gc
import gzip
import hashlib
import io
import json
import math
import multiprocessing as mp
import platform
import re
import subprocess
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(HERE, "results")
SCHEMA = 3

STRONG_SIZES = [10000, 50000, 100000]
WEAK_PER_WORKER = 6250


def say(text=""):
    enc = getattr(sys.stdout, "encoding", None) or "ascii"
    try:
        sys.stdout.write(str(text).encode(enc, errors="replace").decode(enc) + "\n")
    except Exception:
        sys.stdout.write(str(text).encode("ascii", errors="replace").decode("ascii") + "\n")
    sys.stdout.flush()


def fail(message):
    say()
    say("ERROR: " + message)
    sys.exit(1)


def fmt_secs(s):
    if s < 1:
        return "{:.0f} ms".format(s * 1000)
    if s < 120:
        return "{:.1f} s".format(s)
    return "{:.1f} min".format(s / 60)


def ensure_numpy():
    try:
        import numpy  # noqa: F401
        return
    except ImportError:
        pass
    say("NumPy is not installed. Installing it now (one time only)...")
    for extra in ([], ["--user"]):
        try:
            subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "numpy"] + extra,
                           check=True)
            import importlib
            importlib.invalidate_caches()
            import numpy  # noqa: F401
            return
        except Exception:
            continue
    fail("Could not install NumPy. Run:  {} -m pip install numpy".format(sys.executable))


def find_data(given):
    cands = []
    if given:
        cands.append(given)
    for rel in ("data", os.path.join("..", "data"), os.path.join("..", "arti503_stage1", "data"),
                os.path.join("..", "ARTI503_Stage1_code", "arti503_stage1", "data"),
                os.path.join("..", "..", "arti503_stage1", "data")):
        cands.append(os.path.join(HERE, rel))
    for c in cands:
        if os.path.isfile(os.path.join(c, "corpus.jsonl.gz")) and os.path.isfile(os.path.join(c, "manifest.json")):
            return os.path.abspath(c)
    return None


def load_data(folder):
    with open(os.path.join(folder, "manifest.json"), encoding="utf-8") as f:
        manifest = json.load(f)
    corpus = os.path.join(folder, "corpus.jsonl.gz")
    h = hashlib.sha256()
    with open(corpus, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    if h.hexdigest() != manifest["corpus_sha256"]:
        fail("The data file is damaged (checksum does not match). Copy the data folder again.")
    docs = []
    with gzip.open(corpus, "rt", encoding="utf-8") as f:
        for line in f:
            docs.append(json.loads(line)["text"])
    return docs, manifest


def mean_std(values):
    m = sum(values) / len(values)
    if len(values) < 2:
        return m, 0.0
    return m, math.sqrt(sum((v - m) ** 2 for v in values) / (len(values) - 1))


def clean_name(raw):
    return re.sub(r"[^A-Za-z0-9_-]+", "_", (raw or "").strip()).strip("_")[:40]


def worker_counts(logical, physical):
    counts, w = [], 1
    while w <= logical:
        counts.append(w)
        w *= 2
    for extra in (physical, logical):
        if isinstance(extra, int) and extra not in counts and extra <= logical:
            counts.append(extra)
    return sorted(counts)


def repeats_for(n):
    return 2 if n >= 100000 else 3


def render_text(r):
    out = io.StringIO()
    w = out.write
    w("ARTI 503 Project Stage 3 - parallel benchmark (group 9MA2G2)\n")
    w("Member: {}\nDate:   {}\n".format(r["member"], r["timestamp"]))
    w("Status: {}\n\n".format("COMPLETE" if r["complete"] else "INCOMPLETE (" + r.get("stopped_reason", "") + ")"))
    w("System\n")
    for k, v in r["system"].items():
        w("  {:<18} {}\n".format(k, v))
    w("\nStrong scaling (same input, more workers). Times in seconds, mean of repeats.\n")
    w("  {:>8} {:>8} {:>9} {:>8} {:>8} {:>8}  {}\n".format("docs", "workers", "time", "std", "speedup", "effic.", "correct"))
    for row in r["strong"]:
        w("  {:>8,} {:>8} {:>9.3f} {:>8.3f} {:>8} {:>8}  {}\n".format(
            row["docs"], row["workers"], row["mean"], row["std"],
            "-" if row["workers"] == 0 else "{:.2f}x".format(row["speedup"]),
            "-" if row["workers"] == 0 else "{:.0f}%".format(row["efficiency"] * 100),
            "{}/{}".format(row["correct_runs"], row["repeats"])))
    w("  (workers = 0 is the Stage 1 sequential code)\n")
    w("\nWeak scaling ({:,} documents per worker)\n".format(WEAK_PER_WORKER))
    w("  {:>8} {:>8} {:>9} {:>10}  {}\n".format("workers", "docs", "time", "weak eff.", "correct"))
    for row in r["weak"]:
        w("  {:>8} {:>8,} {:>9.3f} {:>9.0f}%  {}\n".format(row["workers"], row["docs"], row["mean"],
                                                            (row.get("weak_efficiency") or 0) * 100,
                                                            "{}/{}".format(row["correct_runs"], row["repeats"])))
    w("\nPool start-up time (seconds, not included above)\n")
    for k, v in r["pool_startup_s"].items():
        w("  {:>3} workers: {:.3f}\n".format(k, v))
    return out.getvalue()


def write_results(result, name):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    jp = os.path.join(RESULTS_DIR, "RESULTS_S3_{}.json".format(name))
    tp = os.path.join(RESULTS_DIR, "RESULTS_S3_{}.txt".format(name))
    tmp = jp + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1, ensure_ascii=False)
    os.replace(tmp, jp)
    with open(tp, "w", encoding="utf-8") as f:
        f.write(render_text(result))
    return jp, tp


def main():
    ap = argparse.ArgumentParser(description="ARTI 503 Stage 3 parallel benchmark")
    ap.add_argument("--name")
    ap.add_argument("--data", help="folder with corpus.jsonl.gz and manifest.json (the Stage 1 data folder)")
    ap.add_argument("--quick", action="store_true", help="short test: 10,000 docs only")
    ap.add_argument("--max-workers", type=int)
    args = ap.parse_args()

    say("=" * 64)
    say(" ARTI 503 Stage 3 - parallel MinHash/LSH benchmark (9MA2G2)")
    say("=" * 64)
    name = clean_name(args.name)
    while not name:
        try:
            name = clean_name(input("Type your first and last name in English, then press Enter: "))
        except EOFError:
            fail("No name given. Run again with:  python run_s3.py --name YourName")

    ensure_numpy()
    sys.path.insert(0, HERE)
    import numpy as np  # noqa: F401
    import dedup
    import par_dedup
    import sysinfo

    folder = find_data(args.data)
    if not folder and not args.data:
        say("No data folder found. Building it now (one time only, needs internet, about 10 minutes)...")
        try:
            import datasets  # noqa: F401
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "datasets"])
        subprocess.run([sys.executable, os.path.join(HERE, "prepare_data.py"), "--out", os.path.join(HERE, "data")])
        folder = find_data(None)
    if not folder:
        fail("Data not found. Copy the 'data' folder from your Stage 1 kit (it has corpus.jsonl.gz\n"
             "and manifest.json) next to run_s3.py, or run:  python run_s3.py --data PATH_TO_DATA")
    say("Data: " + folder)
    docs, manifest = load_data(folder)
    say("  {:,} documents, {}".format(len(docs), manifest.get("source")))
    if manifest.get("synthetic"):
        say("  WARNING: SYNTHETIC test data, not the real data set.")

    system = sysinfo.collect()
    say("CPU: {} | {} physical / {} logical cores | {} GB RAM".format(
        system["cpu_model"], system["physical_cores"], system["logical_cores"], system["ram_gb"]))
    if system.get("on_ac_power") is False:
        say("WARNING: on battery. Plug in the charger for stable timings.")
    logical = system["logical_cores"] if isinstance(system["logical_cores"], int) else (os.cpu_count() or 1)
    counts = worker_counts(logical, system["physical_cores"])
    if args.max_workers:
        counts = [c for c in counts if c <= args.max_workers]
    sizes = [min(n, len(docs)) for n in ([10000] if args.quick else STRONG_SIZES)]
    weak = [] if args.quick else [(w, WEAK_PER_WORKER * w) for w in counts if WEAK_PER_WORKER * w <= len(docs)]
    say("Worker counts: {}".format(counts))
    say("Close other programs and keep the charger plugged in until this finishes.")
    say()

    result = {
        "schema": SCHEMA, "member": name,
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "system": system,
        "settings": {"shingle_size": dedup.SHINGLE_SIZE, "num_perm": dedup.NUM_PERM, "bands": dedup.BANDS,
                     "rows": dedup.ROWS, "jaccard_threshold": dedup.JACCARD_THRESHOLD,
                     "doc_chunk": par_dedup.DOC_CHUNK, "pair_tasks_per_worker": par_dedup.PAIR_TASKS_PER_WORKER,
                     "start_method": mp.get_start_method(), "worker_counts": counts},
        "data": {"n_docs": manifest["n_docs"], "corpus_sha256": manifest["corpus_sha256"],
                 "source": manifest.get("source"), "synthetic": bool(manifest.get("synthetic"))},
        "sequential": [], "strong": [], "weak": [], "pool_startup_s": {}, "complete": False,
    }
    started = time.perf_counter()
    refs = {}

    def seq_reference(n):
        if n in refs:
            return refs[n]
        reps = repeats_for(n)
        runs, ref = [], None
        for rep in range(reps):
            gc.collect(); gc.disable()
            try:
                res = dedup.run_pipeline(docs[:n])
            finally:
                gc.enable()
            if ref is None:
                ref = (res["stats"], res["clusters"])
            runs.append({"total": res["total"], "times": res["times"]})
            say("  sequential  {:>7,} docs  run {}/{}  {}".format(n, rep + 1, reps, fmt_secs(res["total"])))
        m, s = mean_std([x["total"] for x in runs])
        stage = {st: mean_std([x["times"][st] for x in runs])[0] for st in dedup.STAGES}
        acc = dedup.pair_scores(ref[1], manifest["groups"], n)
        result["sequential"].append({
            "docs": n, "repeats": reps, "mean": round(m, 6), "std": round(s, 6),
            "runs": [round(x["total"], 6) for x in runs],
            "stage_mean": {k: round(v, 6) for k, v in stage.items()},
            "phase_mean": {k: round(v, 6) for k, v in par_dedup.seq_phases(stage).items()},
            "stats": ref[0], "accuracy": acc})
        refs[n] = (m, ref[0], ref[1])
        return refs[n]

    try:
        say("Step 1/3  Sequential baseline (Stage 1 code)")
        dedup.run_pipeline(docs[:1000])
        for n in sizes:
            seq_reference(n)
            result["strong"].append({"docs": n, "workers": 0, "mean": result["sequential"][-1]["mean"],
                                     "std": result["sequential"][-1]["std"], "repeats": repeats_for(n),
                                     "correct_runs": repeats_for(n), "speedup": 1.0, "efficiency": 1.0})
        write_results(result, name)

        say()
        say("Step 2/3  Parallel runs (strong scaling) and Step 3/3 (weak scaling)")
        ctx = mp.get_context("spawn")
        for wcount in counts:
            t0 = time.perf_counter()
            pool = ctx.Pool(wcount, initializer=par_dedup.init_worker)
            pool.map(par_dedup.ping, range(wcount * 2))
            result["pool_startup_s"][str(wcount)] = round(time.perf_counter() - t0, 4)
            try:
                par_dedup.run_parallel(docs[:1000], pool, wcount)
                jobs = [("strong", n) for n in sizes] + [("weak", n) for w, n in weak if w == wcount]
                for kind, n in jobs:
                    seq_mean, ref_stats, ref_clusters = seq_reference(n)
                    reps = repeats_for(n)
                    runs, phases, busy, ok = [], [], [], 0
                    for rep in range(reps):
                        gc.collect(); gc.disable()
                        try:
                            res = par_dedup.run_parallel(docs[:n], pool, wcount)
                        finally:
                            gc.enable()
                        good = res["stats"] == ref_stats and res["clusters"] == ref_clusters
                        ok += good
                        runs.append(res["total"]); phases.append(res["times"]); busy.append(res["busy"])
                        say("  {:>6} {:>2} workers  {:>7,} docs  run {}/{}  {}  {}".format(
                            kind, wcount, n, rep + 1, reps, fmt_secs(res["total"]),
                            "correct" if good else "MISMATCH"))
                        del res
                    m, s = mean_std(runs)
                    row = {"docs": n, "workers": wcount, "mean": round(m, 6), "std": round(s, 6),
                           "runs": [round(x, 6) for x in runs], "repeats": reps, "correct_runs": ok,
                           "phase_mean": {k: round(mean_std([p[k] for p in phases])[0], 6) for k in par_dedup.PHASES},
                           "busy_mean": {k: round(mean_std([b[k] for b in busy])[0], 6) for k in par_dedup.PHASES}}
                    if kind == "strong":
                        row["speedup"] = round(seq_mean / m, 4)
                        row["efficiency"] = round(seq_mean / m / wcount, 4)
                        result["strong"].append(row)
                    else:
                        result["weak"].append(row)
                    write_results(result, name)
            finally:
                pool.terminate(); pool.join()

        base = next((r for r in result["weak"] if r["workers"] == 1), None)
        for r in result["weak"]:
            r["weak_efficiency"] = round(base["mean"] / r["mean"], 4) if base else None
        result["strong"].sort(key=lambda r: (r["docs"], r["workers"]))
        result["complete"] = True
    except KeyboardInterrupt:
        result["stopped_reason"] = "stopped by user"
    except Exception as exc:
        result["stopped_reason"] = "error: {}".format(exc)
        result["traceback"] = traceback.format_exc()
        say(result["traceback"])
    for r in result["weak"]:
        r.setdefault("weak_efficiency", None)
    result["elapsed_s"] = round(time.perf_counter() - started, 1)
    jp, tp = write_results(result, name)
    say()
    say("=" * 64)
    say(" DONE in {}".format(fmt_secs(result["elapsed_s"])) if result["complete"] else " FINISHED WITH PROBLEMS")
    say(" Send this file to the group:  " + jp)
    say("=" * 64)
    return 0 if result["complete"] else 2


if __name__ == "__main__":
    mp.freeze_support()
    sys.exit(main())
