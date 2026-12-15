#include "normal_grad.hpp"

#include <cmath>
#include <limits>

using flatppl::normal_grad::Model;
using Real = Model::real_type;

int main([[maybe_unused]] int argc, [[maybe_unused]] char** argv) {
#ifdef FLATPPL_TEST_LINKED
  auto model = Model::linked();
#else
  if (argc != 2) return 2;
  auto model = Model::open(argv[1]);
#endif
  for (std::size_t n : {1, 3, 29, 2}) {
    std::vector<Real> data(n);
    for (std::size_t i = 0; i < n; ++i) data[i] = Real(i % 4) - 1;
    const std::vector<Real> points{0.25, 0.5, -1.5};
    const auto results = model.evaluate_batch(data, points);
    if (results.size() != points.size())
      throw std::runtime_error("missing batch result");
    for (std::size_t p = 0; p < points.size(); ++p) {
      double score = -0.5 * n * std::log(2 * std::acos(-1.0));
      double gradient = 0;
      for (Real y : data) {
        const double residual = y - points[p];
        score -= 0.5 * residual * residual;
        gradient += residual;
      }
      const auto [total, d_mu] = model.evaluate(data, points[p]);
      const double tolerance = 64 * n * std::numeric_limits<Real>::epsilon();
      if (!(std::abs(total - score) < tolerance &&
            std::abs(d_mu - gradient) < tolerance && results[p].d_mu == d_mu &&
            results[p].total == total))
        throw std::runtime_error("incorrect Normal score or gradient");
    }
    if (!model.evaluate_batch(n, data, {}).empty())
      throw std::runtime_error("nonempty result for an empty batch");
    data[0] += 1;
    if (model.evaluate_batch(data, {points[0]})[0].d_mu != results[0].d_mu + 1)
      throw std::runtime_error("reused observations across calls");
  }
}
