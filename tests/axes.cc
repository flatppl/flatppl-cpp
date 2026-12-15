#include "axes.hpp"

#include <string>

using flatppl::axes::Model;
using Real = Model::real_type;

int main([[maybe_unused]] int argc, [[maybe_unused]] char** argv) {
#ifdef FLATPPL_TEST_LINKED
  auto model = Model::linked();
#else
  if (argc != 2) return 2;
  auto model = Model::open(argv[1]);
#endif
  Real x[2][3] = {{1, 2, 3}, {4, 5, 6}};
  const Real v[] = {2, 4, 8};
  auto check = [&](int p, int i, const char* message) {
    try {
      model.evaluate(2, p, x, v, i);
      throw std::logic_error("accepted invalid input");
    } catch (const std::runtime_error& error) {
      if (std::string(error.what()).find(message) == std::string::npos) throw;
    }
  };
  check(4, 2, "x: dimension on axis 1 is 3, p is 4");
  check(3, 4, "index outside the selected axis");
  auto value = model.evaluate(x, v, 2);
  if (value.x.shape != std::array<std::uint64_t, 2>{2, 3} ||
      value.x.data.back() != 6 || value.item != 4)
    throw std::runtime_error("incorrect inferred axes or result");
}
