#include "kmeans.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

namespace kmeans {

double squared_euclidean(const Point& a, const Point& b) {
    double sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double d = a[i] - b[i];
        sum += d * d;
    }
    return sum;
}

double euclidean(const Point& a, const Point& b) {
    return std::sqrt(squared_euclidean(a, b));
}

double inertia(const Dataset& data, const std::vector<int>& labels,
               const std::vector<Point>& centroids) {
    double total = 0.0;
    for (std::size_t i = 0; i < data.size(); ++i) {
        total += squared_euclidean(data[i], centroids[labels[i]]);
    }
    return total;
}

std::vector<double> kmeanspp_probabilities(
    const Dataset& data, const std::vector<Point>& chosen) {
    std::vector<double> weights(data.size(), 0.0);
    double total = 0.0;
    for (std::size_t i = 0; i < data.size(); ++i) {
        double nearest = std::numeric_limits<double>::max();
        for (const Point& c : chosen) {
            nearest = std::min(nearest, squared_euclidean(data[i], c));
        }
        weights[i] = nearest;
        total += nearest;
    }
    if (total > 0.0) {
        for (double& w : weights) w /= total;
    }
    return weights;
}

std::vector<Point> initialise(const Dataset& data, int k, Init init,
                              unsigned seed) {
    if (k < 1 || static_cast<std::size_t>(k) > data.size()) {
        throw std::invalid_argument("k must be between 1 and n_samples");
    }
    std::mt19937 rng(seed);
    std::vector<Point> centroids;
    if (init == Init::Random) {
        std::vector<std::size_t> idx(data.size());
        std::iota(idx.begin(), idx.end(), 0);
        std::shuffle(idx.begin(), idx.end(), rng);
        for (int i = 0; i < k; ++i) centroids.push_back(data[idx[i]]);
        return centroids;
    }
    // k-means++: first centre uniform, each next centre with p ~ D(x)^2.
    std::uniform_int_distribution<std::size_t> pick(0, data.size() - 1);
    centroids.push_back(data[pick(rng)]);
    while (static_cast<int>(centroids.size()) < k) {
        const std::vector<double> probs =
            kmeanspp_probabilities(data, centroids);
        std::discrete_distribution<std::size_t> dist(probs.begin(),
                                                     probs.end());
        centroids.push_back(data[dist(rng)]);
    }
    return centroids;
}

namespace {

std::vector<int> assign(const Dataset& data,
                        const std::vector<Point>& centroids) {
    std::vector<int> labels(data.size(), 0);
    for (std::size_t i = 0; i < data.size(); ++i) {
        double best = std::numeric_limits<double>::max();
        for (std::size_t c = 0; c < centroids.size(); ++c) {
            const double d = squared_euclidean(data[i], centroids[c]);
            if (d < best) {
                best = d;
                labels[i] = static_cast<int>(c);
            }
        }
    }
    return labels;
}

}  // namespace

Result fit_with_initial(const Dataset& data, std::vector<Point> centroids,
                        int max_iterations, double tolerance) {
    const std::size_t k = centroids.size();
    const std::size_t dim = data.front().size();
    Result result;
    double previous_inertia = std::numeric_limits<double>::max();

    for (int iter = 0; iter < max_iterations; ++iter) {
        result.labels = assign(data, centroids);

        // Update step: centroid = mean of its points. An empty cluster is
        // re-seeded at the point worst served by its current centroid.
        std::vector<Point> next(k, Point(dim, 0.0));
        std::vector<std::size_t> counts(k, 0);
        for (std::size_t i = 0; i < data.size(); ++i) {
            counts[result.labels[i]]++;
            for (std::size_t d = 0; d < dim; ++d) {
                next[result.labels[i]][d] += data[i][d];
            }
        }
        for (std::size_t c = 0; c < k; ++c) {
            if (counts[c] > 0) {
                for (double& v : next[c]) v /= static_cast<double>(counts[c]);
            } else {
                std::size_t farthest = 0;
                double worst = -1.0;
                for (std::size_t i = 0; i < data.size(); ++i) {
                    const double d = squared_euclidean(
                        data[i], centroids[result.labels[i]]);
                    if (d > worst) {
                        worst = d;
                        farthest = i;
                    }
                }
                next[c] = data[farthest];
            }
        }
        centroids = next;
        result.labels = assign(data, centroids);
        const double current = inertia(data, result.labels, centroids);
        result.inertia_history.push_back(current);
        result.iterations = iter + 1;
        if (std::abs(previous_inertia - current) <= tolerance) break;
        previous_inertia = current;
    }
    result.centroids = centroids;
    result.inertia = result.inertia_history.back();
    return result;
}

Result fit(const Dataset& data, int k, Init init, unsigned seed,
           int max_iterations, double tolerance) {
    return fit_with_initial(data, initialise(data, k, init, seed),
                            max_iterations, tolerance);
}

double silhouette_score(const Dataset& data, const std::vector<int>& labels) {
    const int k = *std::max_element(labels.begin(), labels.end()) + 1;
    if (k < 2) return 0.0;
    std::vector<std::vector<std::size_t>> members(k);
    for (std::size_t i = 0; i < data.size(); ++i) members[labels[i]].push_back(i);

    double total = 0.0;
    for (std::size_t i = 0; i < data.size(); ++i) {
        const int own = labels[i];
        if (members[own].size() <= 1) continue;  // s(i) defined as 0
        double a = 0.0;
        for (std::size_t j : members[own]) {
            if (j != i) a += euclidean(data[i], data[j]);
        }
        a /= static_cast<double>(members[own].size() - 1);
        double b = std::numeric_limits<double>::max();
        for (int c = 0; c < k; ++c) {
            if (c == own || members[c].empty()) continue;
            double mean = 0.0;
            for (std::size_t j : members[c]) mean += euclidean(data[i], data[j]);
            mean /= static_cast<double>(members[c].size());
            b = std::min(b, mean);
        }
        total += (b - a) / std::max(a, b);
    }
    return total / static_cast<double>(data.size());
}

std::vector<double> elbow_inertias(const Dataset& data, int k_max,
                                   unsigned seed, int restarts) {
    std::vector<double> inertias;
    for (int k = 1; k <= k_max; ++k) {
        double best = std::numeric_limits<double>::max();
        for (int r = 0; r < restarts; ++r) {
            const Result res = fit(data, k, Init::KMeansPlusPlus,
                                   seed + static_cast<unsigned>(r * 1000 + k));
            best = std::min(best, res.inertia);
        }
        inertias.push_back(best);
    }
    return inertias;
}

}  // namespace kmeans
