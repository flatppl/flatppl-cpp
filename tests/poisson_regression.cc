#include "poisson_regression.hpp"

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

using flatppl::poisson_regression::Model;

using Real = Model::real_type;
using Count = Model::counts_element_type;
using Row = std::array<Real, 2>;

static_assert(!std::is_invocable_v<decltype(&Model::evaluate), Model&,
                                   Model::n_element_type, Real (&)[3][3],
                                   Real (&)[2], Count (&)[3]>);

template <std::size_t N>
Real check(Model& model, const std::vector<Row>& x, const Real (&beta)[2],
           const Count (&counts)[N]) {
  double expected = -std::log(2.0 * std::acos(-1.0));
  for (const double coefficient : beta) {
    expected -= 0.5 * coefficient * coefficient;
  }
  for (std::size_t row = 0; row < N; ++row) {
    const double eta = static_cast<double>(x[row][0]) * beta[0] +
                       static_cast<double>(x[row][1]) * beta[1];
    const double count = static_cast<double>(counts[row]);
    expected += count * eta - std::exp(eta) - std::lgamma(count + 1.0);
  }
  const Real actual = model.evaluate(N, x, beta, counts).log_posterior;
  const double tolerance =
      64 * std::numeric_limits<Real>::epsilon() * std::abs(expected);
  if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance) {
    throw std::runtime_error("wrong Poisson regression log posterior");
  }
  return actual;
}

int main([[maybe_unused]] int argc, [[maybe_unused]] char** argv) {
#ifdef FLATPPL_TEST_LINKED
  auto model = Model::linked();
#else
  if (argc != 2) return 2;
  auto model = Model::open(argv[1]);
#endif
  const Real beta[] = {0.25, 0.5};
  const Count counts[] = {0, 2, 4};
  const Real log_posterior =
      check(model, {{1, -1}, {1, 0}, {1, 2}}, beta, counts);
  const Count zero[] = {0};
  check(model, {{1, -1}}, beta, zero);

  const std::vector<Real> flat_x{1, -1, 1, 0, 1, 2};
  if (model.evaluate(3, flat_x, beta, counts).log_posterior != log_posterior) {
    throw std::runtime_error("flat input and row vectors disagree");
  }

  const std::vector<Real> partial_row{1};
  try {
    model.evaluate(1, partial_row, beta, zero);
    throw std::logic_error("accepted a partial matrix row");
  } catch (const std::runtime_error& error) {
    if (std::string(error.what())
            .find("x: buffer length 1 is not a multiple of row width 2") ==
        std::string::npos)
      throw;
  }
}
