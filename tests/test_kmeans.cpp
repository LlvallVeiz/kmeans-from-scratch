// Hand-checked tests. Build & run with `make test`.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include "dataset.hpp"
#include "kmeans.hpp"

namespace {

int failures = 0;

void check(bool condition, const char* name) {
    std::printf("[%s] %s\n", condition ? "PASS" : "FAIL", name);
    if (!condition) ++failures;
}

bool near(double a, double b, double eps = 1e-9) { return std::abs(a - b) <= eps; }

}  // namespace

int main() {
    using namespace kmeans;

    // 1) One Lloyd iteration, computed by hand.
    // Points (0,0) (0,1) (10,0) (10,1); start centroids (0,0) and (10,0).
    // Assignment: first two -> c0, last two -> c1.
    // Update: c0 = (0, 0.5), c1 = (10, 0.5). Inertia = 4 * 0.25 = 1.0.
    {
        const Dataset data = {{0, 0}, {0, 1}, {10, 0}, {10, 1}};
        const Result r = fit_with_initial(data, {{0, 0}, {10, 0}});
        check(near(r.centroids[0][0], 0.0) && near(r.centroids[0][1], 0.5),
              "hand iteration: centroid 0 moves to (0, 0.5)");
        check(near(r.centroids[1][0], 10.0) && near(r.centroids[1][1], 0.5),
              "hand iteration: centroid 1 moves to (10, 0.5)");
        check(near(r.inertia, 1.0), "hand iteration: inertia == 1.0");
    }

    // 2) k-means++ probabilities by hand.
    // Chosen centre (0,0); points (0,0), (3,4), (6,8) have D^2 = 0, 25, 100,
    // so p = 0, 25/125 = 0.2, 100/125 = 0.8.
    {
        const Dataset data = {{0, 0}, {3, 4}, {6, 8}};
        const std::vector<double> p = kmeanspp_probabilities(data, {{0, 0}});
        check(near(p[0], 0.0) && near(p[1], 0.2) && near(p[2], 0.8),
              "k-means++ probabilities are 0, 0.2, 0.8");
    }

    // 3) Inertia never increases across Lloyd iterations.
    {
        const dataset::Blobs blobs =
            dataset::make_blobs({{0, 0}, {6, 1}, {1, 6}, {7, 7}}, 75, 0.7, 42);
        const Result r = fit(blobs.points, 4, Init::Random, 3);
        bool monotone = true;
        for (std::size_t i = 1; i < r.inertia_history.size(); ++i) {
            if (r.inertia_history[i] > r.inertia_history[i - 1] + 1e-9) {
                monotone = false;
            }
        }
        check(monotone, "inertia history is non-increasing");
        check(r.iterations >= 1 && r.inertia > 0.0, "fit converges with inertia > 0");
    }

    // 4) Recovers planted centroids approximately (worst error < 0.5,
    //    well under the 0.7 blob stddev and the ~5+ centre separation).
    {
        const std::vector<Point> centers = {{0, 0}, {6, 1}, {1, 6}, {7, 7}};
        const dataset::Blobs blobs = dataset::make_blobs(centers, 75, 0.7, 42);
        const Result r = fit(blobs.points, 4, Init::KMeansPlusPlus, 42);
        double worst = 0.0;
        for (const Point& t : centers) {
            double best = 1e18;
            for (const Point& f : r.centroids) best = std::min(best, euclidean(t, f));
            worst = std::max(worst, best);
        }
        check(worst < 0.5, "recovered centroids within 0.5 of planted centres");
        const double sil = silhouette_score(blobs.points, r.labels);
        check(sil > 0.5 && sil <= 1.0, "silhouette of planted blobs > 0.5");
    }

    // 5) Empty cluster handling: duplicate starting centroids must not
    //    produce NaN and every cluster ends up non-empty here.
    {
        const Dataset data = {{0, 0}, {0.1, 0}, {10, 0}, {10.1, 0}};
        const Result r = fit_with_initial(data, {{0, 0}, {0, 0}});
        bool finite = true;
        for (const Point& c : r.centroids) {
            for (double v : c) finite = finite && std::isfinite(v);
        }
        std::vector<int> counts(2, 0);
        for (int label : r.labels) counts[label]++;
        check(finite, "empty cluster: centroids stay finite");
        check(counts[0] > 0 && counts[1] > 0,
              "empty cluster: re-seeding fills both clusters");
    }

    // 6) Elbow inertias strictly decrease with k on blob data.
    {
        const dataset::Blobs blobs =
            dataset::make_blobs({{0, 0}, {6, 1}, {1, 6}, {7, 7}}, 75, 0.7, 42);
        const std::vector<double> inertias = elbow_inertias(blobs.points, 6, 42, 3);
        bool decreasing = true;
        for (std::size_t i = 1; i < inertias.size(); ++i) {
            if (!(inertias[i] < inertias[i - 1])) decreasing = false;
        }
        check(decreasing, "elbow inertia strictly decreases with k");
    }

    std::printf("\n%s (%d failure%s)\n", failures == 0 ? "ALL TESTS PASSED" : "FAILURES",
                failures, failures == 1 ? "" : "s");
    return failures == 0 ? 0 : 1;
}
