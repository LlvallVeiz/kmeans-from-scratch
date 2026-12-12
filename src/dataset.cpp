#include "dataset.hpp"

#include <random>

namespace dataset {

Blobs make_blobs(const std::vector<kmeans::Point>& centers, int n_per_blob,
                 double stddev, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> noise(0.0, stddev);
    Blobs blobs;
    blobs.true_centers = centers;
    for (std::size_t c = 0; c < centers.size(); ++c) {
        for (int i = 0; i < n_per_blob; ++i) {
            kmeans::Point p = centers[c];
            for (double& v : p) v += noise(rng);
            blobs.points.push_back(p);
            blobs.true_labels.push_back(static_cast<int>(c));
        }
    }
    return blobs;
}

}  // namespace dataset
