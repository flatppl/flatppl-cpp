#include "native_array.hpp"

#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>

int main([[maybe_unused]] int argc, [[maybe_unused]] char** argv) {
  using flatppl::native_array::Model;
#ifdef FLATPPL_TEST_LINKED
  auto model = Model::linked();
#else
  if (argc != 2) return 2;
  auto model = Model::open(argv[1]);
#endif
  using Real = Model::real_type;
  Real x[2][3][4][5]{};
  x[1][0][2][3] = 7;
  const auto result = model.evaluate(x);

  std::vector<Real> expected(2 * 3 * 4 * 5);
  expected[3 * 4 * 5 + 2 * 5 + 3] = 7;
  if (result.x.shape != std::array<std::uint64_t, 4>{2, 3, 4, 5} ||
      result.x.data != expected) {
    throw std::runtime_error("native array shape or row-major data changed");
  }
}
