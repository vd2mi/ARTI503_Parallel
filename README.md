# ARTI 503 - Parallel Near-Duplicate Detection (Group 9MA2G2)

MinHash + LSH near-duplicate detector for Arabic web text.

## Stage 1 - sequential version

- `ARTI503_Stage1_code/arti503_stage1/` - pipeline (`dedup.py`), benchmark runner (`run.py`), system info (`sysinfo.py`)
- `ARTI503_Stage1_code/tools/` - data preparation, packaging and result merging
- `ARTI503_Stage1_code/results/` - benchmark results from all 11 members

Run: `python run.py --name YourName`

## Assignment 2 - race conditions and synchronisation (multi-core V1)

- `ARTI503_A2/omp.cpp` - C++ OpenMP: sequential, race, critical, atomic and reduction versions
- `ARTI503_A2/par.py` - Python multiprocessing: race, lock, per-update lock and reduction versions
- `ARTI503_A2/run_a2.py` - compiles the C++ code, runs every version at 1, 2, 4 and 8 workers and checks each run against the sequential result
- `ARTI503_A2/results/` - results (Intel Core i5-14400F)

Run: `py run_a2.py --name YourName` (needs g++ with OpenMP; on Windows it installs WinLibs through winget if missing)

## Stage 3 - parallel version (multi-core, Python multiprocessing)

- `ARTI503_Stage3/par_dedup.py` - parallel pipeline: shingling + MinHash in document chunks, LSH one task per band, candidate verification over shared memory, sequential union-find. No shared mutable state; each phase ends with a reduction in the parent.
- `ARTI503_Stage3/dedup.py`, `sysinfo.py` - Stage 1 sequential pipeline and system info (unchanged), used as the baseline
- `ARTI503_Stage3/run_s3.py` - benchmark runner: sequential baseline at 10k/50k/100k docs, strong scaling at 1, 2, 4, 8 ... up to all logical cores, weak scaling at 6,250 docs per worker. Every parallel run is checked against the sequential checksums and clusters.
- `ARTI503_Stage3/prepare_data.py` - rebuilds the Stage 1 data set (same SHA-256) if the data folder is missing
- `ARTI503_Stage3/results/` - results on two architectures: AMD Ryzen 9 9950X (16C/32T, best 7.67x at 16 workers) and Intel Core i5-14400F (6P+4E, 16T, best 6.38x at 16 workers), 100k docs

Run on Windows: double-click `ARTI503_Stage3/run_windows.bat`. Mac/Linux: `python3 run_s3.py --name YourName`. Send `results/RESULTS_S3_YourName.json` to Khalid.

Data: FineWeb-2 (arb_Arab), not included in the repo because of size. `run_a2.py` looks for it in `../arti503_stage1/data/` or `ARTI503_A2/data/`.
