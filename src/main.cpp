// Demo: cluster 4 planted Gaussian blobs, compare random vs k-means++
// initialisation, and check recovered centroids against ground truth.
#include <algorithm>
#include <cstdio>
#include <vector>

#include "dataset.hpp"
#include "kmeans.hpp"

namespace {

void print_point(const char* label, const kmeans::Point& p) {
    std::printf("%s (%.3f, %.3f)", label, p[0], p[1]);
}

// Best-matching distance from each true centre to a recovered centroid.
double worst_centroid_error(const std::vector<kmeans::Point>& truth,
                            const std::vector<kmeans::Point>& found) {
    double worst = 0.0;
    for (const auto& t : truth) {
        double best = 1e18;
        for (const auto& f : found) best = std::min(best, kmeans::euclidean(t, f));
        worst = std::max(worst, best);
    }
    return worst;
}

}  // namespace

int main() {
    const std::vector<kmeans::Point> centers = {
        {0.0, 0.0}, {6.0, 1.0}, {1.0, 6.0}, {7.0, 7.0}};
    const dataset::Blobs blobs = dataset::make_blobs(centers, 75, 0.7, 42);
    std::printf("dataset: %zu points, %zu planted blobs (stddev 0.7, seed 42)\n\n",
                blobs.points.size(), centers.size());

    for (const auto init : {kmeans::Init::Random, kmeans::Init::KMeansPlusPlus}) {
        const char* name =
            init == kmeans::Init::Random ? "random init   " : "k-means++ init";
        // Average inertia over 20 seeds: init quality is a distribution,
        // not a single lucky run.
        double total_inertia = 0.0;
        double worst_inertia = 0.0;
        for (unsigned seed = 0; seed < 20; ++seed) {
            const kmeans::Result r = kmeans::fit(blobs.points, 4, init, seed);
            total_inertia += r.inertia;
            worst_inertia = std::max(worst_inertia, r.inertia);
        }
        std::printf("%s  mean inertia over 20 seeds = %.2f   worst = %.2f\n",
                    name, total_inertia / 20.0, worst_inertia);
    }

    const kmeans::Result result =
        kmeans::fit(blobs.points, 4, kmeans::Init::KMeansPlusPlus, 42);
    std::printf("\nk-means++ run (seed 42): iterations=%d  inertia=%.2f  "
                "silhouette=%.4f\n",
                result.iterations, result.inertia,
                kmeans::silhouette_score(blobs.points, result.labels));
    std::printf("inertia history:");
    for (double v : result.inertia_history) std::printf(" %.2f", v);
    std::printf("\n\nrecovered centroids vs ground truth:\n");
    for (std::size_t i = 0; i < centers.size(); ++i) {
        print_point("  true ", centers[i]);
        // Nearest recovered centroid to this true centre.
        const auto& found = *std::min_element(
            result.centroids.begin(), result.centroids.end(),
            [&](const kmeans::Point& a, const kmeans::Point& b) {
                return kmeans::euclidean(a, centers[i]) <
                       kmeans::euclidean(b, centers[i]);
            });
        print_point("   found", found);
        std::printf("   error=%.3f\n", kmeans::euclidean(found, centers[i]));
    }
    std::printf("worst centroid error: %.3f\n",
                worst_centroid_error(centers, result.centroids));
    return 0;
}
