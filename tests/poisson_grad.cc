#include "poisson_grad.hpp"

#include <cmath>
#include <limits>
#include <string>

using flatppl::poisson_grad::Model;
using Real = Model::real_type;
using Count = Model::counts_element_type;

int main([[maybe_unused]] int argc, [[maybe_unused]] char** argv) {
#ifdef FLATPPL_TEST_LINKED
  auto model = Model::linked();
#else
  if (argc != 2) return 2;
  auto model = Model::open(argv[1]);
#endif
  const Real a[] = {0.25, 0.5};
  const Real b[] = {-0.75, 0};
  for (std::size_t n : {1, 3, 29, 2}) {
    std::vector<std::array<Real, 2>> x(n);
    std::vector<Count> counts(n);
    for (std::size_t i = 0; i < n; ++i) {
      x[i] = {1, Real(i % 4) - 1};
      counts[i] = static_cast<Count>(i % 5);
    }
    const std::vector<std::array<Real, 2>> points{{a[0], a[1]}, {b[0], b[1]}};
    auto batch = model.evaluate_batch(x, counts, points);
    if (batch.size() != 2) throw std::runtime_error("wrong batch size");
    for (std::size_t p = 0; p < batch.size(); ++p) {
      const auto& beta = p == 0 ? a : b;
      double score = -std::log(2 * std::acos(-1.0)) -
                     0.5 * (beta[0] * beta[0] + beta[1] * beta[1]);
      double gradient[] = {-beta[0], -beta[1]};
      for (std::size_t i = 0; i < n; ++i) {
        double eta = beta[0] + x[i][1] * beta[1];
        double rate = std::exp(eta);
        score += counts[i] * eta - rate - std::lgamma(counts[i] + 1.0);
        for (std::size_t k = 0; k < 2; ++k)
          gradient[k] += x[i][k] * (counts[i] - rate);
      }
      const auto [log_posterior, d_beta] = model.evaluate(x, beta, counts);
      const double tolerance = 64 * n * std::numeric_limits<Real>::epsilon();
      if (!(std::abs(log_posterior - score) < tolerance &&
            d_beta.shape[0] == 2 &&
            std::abs(d_beta.data[0] - gradient[0]) < tolerance &&
            std::abs(d_beta.data[1] - gradient[1]) < tolerance &&
            batch[p].log_posterior == log_posterior &&
            batch[p].d_beta.data == d_beta.data))
        throw std::runtime_error("incorrect Poisson posterior or gradient");
    }
    const Real bad[] = {0.25};
    try {
      model.evaluate_batch(x, counts, {a, bad});
      throw std::logic_error("accepted a partial parameter point");
    } catch (const std::runtime_error& error) {
      if (std::string(error.what()).find("beta") == std::string::npos) throw;
    }
    if (model.evaluate(n, x, a, counts).d_beta.data != batch[0].d_beta.data)
      throw std::runtime_error("failed batch damaged the next evaluation");
  }
}
