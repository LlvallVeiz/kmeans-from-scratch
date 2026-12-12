# Research notes — kmeans-from-scratch

## What was implemented and why

- **Lloyd's algorithm** (`src/kmeans.cpp`): alternate assignment
  (nearest centroid by squared Euclidean distance — the square root is
  monotone, so skipping it changes nothing and saves time) and update
  (centroid = cluster mean, the minimiser of squared distance). Both
  steps never increase inertia, hence convergence to a local optimum;
  the test suite asserts the recorded inertia history is non-increasing.
- **k-means++ initialisation**: first centre uniform at random, each
  subsequent centre sampled with probability proportional to `D(x)^2`.
  Arthur & Vassilvitskii proved an O(log k) approximation guarantee for
  the expected inertia and showed large practical speedups/quality gains
  over random seeding. Our measurement matches the claim: over 20 seeds
  on 4 planted blobs, random init mean inertia 516.45 (worst 1732.36)
  vs k-means++ 310.24 every run.
- **Empty-cluster re-seeding**: a centroid that loses all points is
  moved to the point with the largest distance to its assigned centroid.
  Alternatives (dropping the cluster, random re-seed) either change `k`
  silently or are non-deterministic; farthest-point re-seeding targets
  exactly the region the current solution serves worst.
- **Elbow method**: inertia for `k = 1..8`, best of 5 restarts each.
  Inertia always decreases with `k`, so the signal is the change in
  slope: 1622.86 → 310.24 at the true `k = 4`, then <35 per extra
  cluster.
- **Silhouette score** (Rousseeuw, 1987): mean over points of
  `(b - a) / max(a, b)`. Peaks at the planted `k = 4` (0.7719) on the
  demo data, agreeing with the elbow. Singleton clusters contribute 0,
  per the original definition's convention.
- **Ground-truth benchmark**: Gaussian blobs with known centres
  (`src/dataset.cpp`, `std::mt19937` + `std::normal_distribution`), so
  centroid recovery can be measured directly (worst error 0.153 against
  blob stddev 0.7) instead of only eyeballing cluster plots.

## Sources

- Lloyd, S. P. (1982). "Least squares quantization in PCM." *IEEE
  Transactions on Information Theory* 28(2), 129–137.
  https://ieeexplore.ieee.org/document/1056489
- MacQueen, J. (1967). "Some methods for classification and analysis of
  multivariate observations." *Proceedings of the Fifth Berkeley
  Symposium on Mathematical Statistics and Probability*.
  https://projecteuclid.org/ebooks/berkeley-symposium-on-mathematical-statistics-and-probability/Proceedings-of-the-Fifth-Berkeley-Symposium-on-Mathematical-Statistics-and/chapter/Some-methods-for-classification-and-analysis-of-multivariate-observations/bsmsp/1200512992
- Arthur, D., & Vassilvitskii, S. (2007). "k-means++: The Advantages of
  Careful Seeding." *Proceedings of the Eighteenth Annual ACM-SIAM
  Symposium on Discrete Algorithms*.
  https://dl.acm.org/doi/10.5555/1283383.1283494
- Rousseeuw, P. J. (1987). "Silhouettes: A graphical aid to the
  interpretation and validation of cluster analysis." *Journal of
  Computational and Applied Mathematics* 20, 53–65.
  https://www.sciencedirect.com/science/article/pii/0377042787901257
- scikit-learn documentation, "K-Means" — behavioural reference for
  inertia, k-means++ seeding, and empty-cluster handling.
  https://scikit-learn.org/stable/modules/clustering.html
