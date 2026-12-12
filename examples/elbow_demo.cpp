// Elbow method + silhouette across k, on data with 4 planted blobs.
// Both criteria should point at k = 4 without being told the truth.
#include <cstdio>
#include <vector>

#include "dataset.hpp"
#include "kmeans.hpp"

int main() {
    const std::vector<kmeans::Point> centers = {
        {0.0, 0.0}, {6.0, 1.0}, {1.0, 6.0}, {7.0, 7.0}};
    const dataset::Blobs blobs = dataset::make_blobs(centers, 75, 0.7, 42);

    const std::vector<double> inertias =
        kmeans::elbow_inertias(blobs.points, 8, 42, 5);
    std::printf("%3s %12s %12s\n", "k", "inertia", "silhouette");
    for (int k = 1; k <= 8; ++k) {
        double silhouette = 0.0;
        if (k >= 2) {
            const kmeans::Result r =
                kmeans::fit(blobs.points, k, kmeans::Init::KMeansPlusPlus, 42);
            silhouette = kmeans::silhouette_score(blobs.points, r.labels);
        }
        std::printf("%3d %12.2f %12.4f\n", k, inertias[k - 1], silhouette);
    }
    std::printf("\nplanted truth: k = 4\n");
    return 0;
}
