// K-means clustering from scratch: Lloyd's algorithm, random and
// k-means++ initialisation, inertia (WCSS), elbow method, silhouette.
// No external dependencies; only the C++17 standard library.
#pragma once

#include <cstddef>
#include <vector>

namespace kmeans {

using Point = std::vector<double>;
using Dataset = std::vector<Point>;

enum class Init { Random, KMeansPlusPlus };

struct Result {
    std::vector<Point> centroids;
    std::vector<int> labels;
    double inertia = 0.0;                  // final within-cluster sum of squares
    std::vector<double> inertia_history;   // inertia after each iteration
    int iterations = 0;
};

double squared_euclidean(const Point& a, const Point& b);
double euclidean(const Point& a, const Point& b);

// Inertia / WCSS: sum of squared distances to the assigned centroid.
double inertia(const Dataset& data, const std::vector<int>& labels,
               const std::vector<Point>& centroids);

// k-means++ sampling probabilities for the *next* centre given the centres
// chosen so far: p(x) proportional to D(x)^2, the squared distance to the
// nearest existing centre. Exposed so tests can check it by hand.
std::vector<double> kmeanspp_probabilities(
    const Dataset& data, const std::vector<Point>& chosen);

std::vector<Point> initialise(const Dataset& data, int k, Init init,
                              unsigned seed);

// Lloyd's algorithm from explicit starting centroids (used by tests and
// by fit()). Empty clusters are re-seeded at the point farthest from its
// own centroid, so a centroid never becomes NaN.
Result fit_with_initial(const Dataset& data, std::vector<Point> centroids,
                        int max_iterations = 300, double tolerance = 1e-9);

Result fit(const Dataset& data, int k, Init init = Init::KMeansPlusPlus,
           unsigned seed = 42, int max_iterations = 300,
           double tolerance = 1e-9);

// Mean silhouette coefficient in [-1, 1]; higher means better separated.
double silhouette_score(const Dataset& data, const std::vector<int>& labels);

// Inertia for k = 1..k_max (best of `restarts` runs each) for the elbow method.
std::vector<double> elbow_inertias(const Dataset& data, int k_max,
                                   unsigned seed = 42, int restarts = 5);

}  // namespace kmeans
