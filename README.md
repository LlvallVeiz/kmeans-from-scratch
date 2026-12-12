# kmeans-from-scratch

K-means clustering implemented from scratch in dependency-free C++17:
Lloyd's algorithm, random and k-means++ initialisation, inertia (WCSS),
the elbow method, silhouette score, and empty-cluster handling. The only
library used is the C++ standard library — every distance, assignment,
and centroid update is written out in this repository.

Built by [Muhammad Rivaldy Pratama](https://github.com/LlvallVeiz) (LlvallVeiz).

## Background

K-means partitions points into `k` clusters by alternating two steps
(Lloyd's algorithm): assign each point to its nearest centroid
(Euclidean distance), then move each centroid to the mean of its points.
Each step can only lower the **inertia** — the within-cluster sum of
squared distances (WCSS) — so the procedure always converges, but only
to a *local* optimum. Where it lands depends heavily on the starting
centroids, which is why initialisation matters:

- **Random init** picks `k` data points uniformly. Two seeds can land in
  the same blob, splitting it while two real clusters get merged.
- **k-means++** (Arthur & Vassilvitskii, 2007) picks the first centre
  uniformly, then each next centre with probability proportional to
  `D(x)^2`, the squared distance to the nearest already-chosen centre.
  Centres start spread out, which provably improves the expected
  approximation quality and, in practice, removes most bad runs.

Choosing `k` is the other half of the problem. This repo implements two
standard diagnostics: the **elbow method** (inertia vs `k`; look for the
kink where extra clusters stop paying off) and the **silhouette score**
(per point, `(b - a) / max(a, b)` where `a` is mean distance to its own
cluster and `b` to the nearest other cluster; averaged over all points,
in `[-1, 1]`).

## Project structure

```
include/
  kmeans.hpp    Public API: fit, inertia, silhouette, elbow, k-means++
  dataset.hpp   Synthetic Gaussian-blob generator (known ground truth)
src/
  kmeans.cpp    Lloyd's algorithm, initialisation, metrics
  dataset.cpp   Blob generation with std::mt19937 (reproducible)
  main.cpp      Demo: random vs k-means++ init, centroid recovery
examples/
  elbow_demo.cpp  Inertia + silhouette for k = 1..8
tests/
  test_kmeans.cpp Hand-checked tests (no test framework needed)
docs/
  RESEARCH.md     Sources and design notes
Makefile
```

## How to run

Requires a C++17 compiler and `make`. No dependencies.

```bash
make            # builds build/demo, build/elbow_demo, build/test_kmeans
./build/demo
./build/elbow_demo
make test
```

## Example output (real run, fixed seeds)

`./build/demo` — 300 points from 4 planted blobs (stddev 0.7):

```
dataset: 300 points, 4 planted blobs (stddev 0.7, seed 42)

random init     mean inertia over 20 seeds = 516.45   worst = 1732.36
k-means++ init  mean inertia over 20 seeds = 310.24   worst = 310.24

k-means++ run (seed 42): iterations=3  inertia=310.24  silhouette=0.7719
inertia history: 310.49 310.24 310.24

recovered centroids vs ground truth:
  true  (0.000, 0.000)   found (-0.094, 0.102)   error=0.138
  true  (6.000, 1.000)   found (5.998, 0.972)   error=0.028
  true  (1.000, 6.000)   found (0.989, 5.918)   error=0.083
  true  (7.000, 7.000)   found (6.924, 7.133)   error=0.153
worst centroid error: 0.153
```

The init comparison is the headline: over 20 seeds, random init averages
inertia 516 with a worst case of 1732 (two centres stuck in one blob),
while k-means++ lands on the same optimum (310.24) every time.

`./build/elbow_demo` — both diagnostics find the planted `k = 4` without
being told:

```
  k      inertia   silhouette
  1      5872.05       0.0000
  2      3078.16       0.4812
  3      1622.86       0.5800
  4       310.24       0.7719
  5       279.45       0.6562
  6       248.07       0.5493
  7       222.20       0.5482
  8       204.22       0.4399

planted truth: k = 4
```

Inertia collapses up to `k = 4` (1622.86 → 310.24) and then only creeps
down — the elbow — and silhouette peaks at `k = 4` (0.7719).

## Design decisions

- **Empty clusters are re-seeded**, not left as NaN: if a centroid loses
  all its points, it is moved onto the point farthest from its own
  centroid (the worst-served point), and Lloyd's algorithm continues.
  Covered by a test with duplicate starting centroids.
- **Convergence on inertia**, not centroid movement: stop when inertia
  changes by at most `1e-9` (configurable), with a 300-iteration cap.
  The full inertia history is returned so callers can verify the
  monotone decrease Lloyd's algorithm guarantees.
- **k-means++ probabilities are a public function**
  (`kmeanspp_probabilities`) so the `D(x)^2` weighting can be
  unit-tested against hand-computed values (0, 0.2, 0.8 on a 3-point case).
- **Reproducibility**: all randomness flows from explicit seeds through
  `std::mt19937`; the dataset generator is seeded too, so every number
  in this README reproduces exactly.
- **Elbow uses restarts** (best of 5 runs per `k`) so a single bad init
  cannot fake or hide the elbow.

## Limitations

- Euclidean distance only, so clusters are implicitly spherical and
  similar-sized; elongated or density-based structure needs other
  algorithms (e.g. DBSCAN, Gaussian mixtures).
- Features are not scaled — with real data, standardise columns first or
  the largest-scale feature dominates the distance.
- Silhouette is O(n²) in time and is computed exactly; for very large
  `n`, subsample before scoring.
- `k` must still be chosen by the user; elbow + silhouette are
  diagnostics, not proof.

## References

See [docs/RESEARCH.md](docs/RESEARCH.md) for sources.
