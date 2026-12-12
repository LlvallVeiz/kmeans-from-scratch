// Synthetic Gaussian-blob dataset with known ground-truth centres,
// generated with std::mt19937 so every run is reproducible.
#pragma once

#include "kmeans.hpp"

namespace dataset {

struct Blobs {
    kmeans::Dataset points;
    std::vector<int> true_labels;
    std::vector<kmeans::Point> true_centers;
};

// `n_per_blob` points around each centre in `centers`, isotropic Gaussian
// noise with standard deviation `stddev`.
Blobs make_blobs(const std::vector<kmeans::Point>& centers, int n_per_blob,
                 double stddev, unsigned seed);

}  // namespace dataset
