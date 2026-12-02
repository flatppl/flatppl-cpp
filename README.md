# FlatPPL C++ CPU prototype

This prototype builds a complete FlatPPL query into a native shared library
and typed C++ header. The library embeds the query and its IREE CPU runtime.
The command-line interface and generated APIs may change.

## Build

Build the [Poisson regression example](examples/poisson_regression.flatppl)
to evaluate the unnormalized log posterior of an intercept and a slope.
The model adds the log likelihood of the observed counts to the log prior.

Use Python 3.9 or newer, CMake 3.26 or newer, a native C/C++ toolchain, a
FlatPPL executable, and an IREE compiler with matching IREE source. The local
IREE checkout needs its `benchmark`, `flatcc`, and `printf` submodules.

```sh
./flatppl-build examples/poisson_regression.flatppl --out-dir build/poisson_regression \
  --flatppl /path/to/flatppl \
  --iree-dir /path/to/iree \
  --iree-compile /path/to/iree-compile
```

The command inherits FlatPPL's precision. Use the default `f32` for the Poisson
example. Use `--dtype f64` for models supported in double precision. Use a
separate output directory for each precision. Set `--name` to give linked
models distinct names.

Use the fetch flags to download pinned tools explicitly. The command builds
FlatPPL from source and downloads the IREE compiler. It caches the tools and
shares the CPU runtime build across models.

```sh
./flatppl-build examples/poisson_regression.flatppl --out-dir build/poisson_regression \
  --fetch-flatppl --fetch-iree
```

Add `--build-iree-from-source` to build the compiler from the selected IREE
source. Use `--iree-dir` with a prepared checkout to build offline. Add
`--fetch-iree` to authorize fetching source and submodules for the source build.

See [IREE workarounds](docs/workarounds.md) for the StableHLO changes applied
before compilation.

## Call the model

Each row of the design matrix contains `1` for the intercept and one predictor
value. Pass one coefficient per column and one observed count per row.

```cpp
#include "poisson_regression.hpp"

#include <cstdint>

float log_posterior(const char* library_path) {
  auto model = flatppl::poisson_regression::Model::open(library_path);
  const float x[3][2] = {
      {1.0f, -1.0f},
      {1.0f,  0.0f},
      {1.0f,  2.0f},
  };
  const float beta[] = {0.25f, 0.5f};
  const std::int32_t counts[] = {0, 2, 4};
  return model.evaluate(3, x, beta, counts).log_posterior;
}
```

The output directory contains a CMake package. Set `poisson_regression_DIR`
to that directory when configuring the caller. Both targets provide the
headers and require C++17.

```cmake
find_package(poisson_regression CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE flatppl::poisson_regression::headers)
```

Use `flatppl::poisson_regression` with `Model::linked()` to link the model
directly. Use the `::headers` target with `Model::open(path)` to load it
at runtime.

Pass arguments in the order declared by the FlatPPL query. The wrapper infers
the shape of a built-in array of any rank and of a one-dimensional
`std::array` or `std::vector`. For a matrix with a fixed positive width,
pass a vector of rows, such as `std::vector<std::array<float, 2>>`, or a flat
vector in row order. The compiler checks the width of C arrays and row vectors.
The wrapper checks flat vectors for incomplete rows.

The generated `Model` provides an element type for each input field, such as
`Model::counts_element_type`. It also provides `Model::real_type` when the
query inputs and outputs use a single floating-point type. Pass one generated
argument per record or table with multiple fields. The wrapper packs its
fields into ordered tensor leaves.

A query with one four-dimensional input accepts a C++ array directly.

```cpp
using Real = Model::real_type;
Real x[2][3][4][5]{};
x[1][0][2][3] = 7;
auto result = model.evaluate(x);
```

C++17 requires compile-time bounds for this array declaration. For dimensions
known at runtime, pass a dense row-major buffer as
`flatppl::TensorView<Real, 4>{values.data(), values.size(), {a, b, c, d}}`.
The view borrows the buffer. Its size counts elements, and the last index
varies fastest. The query fixes the rank. Dynamic dimensions can vary between
calls. The wrapper checks a leading dimension declared by another scalar input.

Reuse a model instance across calls. Pass observations and parameters each
time. Give concurrent callers separate instances. C++ results own their data.
The C API in `flatppl.h` keeps results until the next call on that context.

The prototype supports dense real, integer, and Boolean tensor queries that
lower through the existing StableHLO log-density mode. It reports incompatible
signatures and propagates IREE errors and FlatPPL runtime status.

## Verify

Build the Poisson example, then point the tests at its output directory.

```sh
cmake -S tests -B build/tests -DMODEL_DIR="$PWD/build/poisson_regression"
cmake --build build/tests --config Release
ctest --test-dir build/tests -C Release --output-on-failure
```

Both consumers compare the log posterior against the Normal prior and Poisson
likelihood formulas. They also check that the wrapper rejects an incomplete row.

Build `examples/linear_regression.flatppl` and configure the same tests with
`-DMODEL_NAME=linear_regression`. The model takes a row count, an `N×P`
design matrix, a length-`P` coefficient vector, and a length-`N` response
vector. The C++ test calls `model.evaluate(n, x, beta, y)` with 4, 32, 128,
and 1024 rows on the same model.

For the four-dimensional array test, build `tests/native_array.flatppl` and
configure the test project with its output directory and `-DMODEL_NAME=native_array`.

## License

[MIT](LICENSE)
