#ifndef FLATPPL_MODEL_HPP
#define FLATPPL_MODEL_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#if __cplusplus >= 202100L && __has_include(<mdspan>)
#include <mdspan>
#endif

#ifdef FLATPPL_USE_EIGEN
#include <Eigen/Core>
#endif

#include "flatppl.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace flatppl {

template <typename Integer>
Integer extent(std::uint64_t size) {
  if (size > static_cast<std::uint64_t>((std::numeric_limits<Integer>::max)()))
    throw std::length_error(
        "FlatPPL dimension exceeds the model integer range");
  return static_cast<Integer>(size);
}

template <typename T, std::size_t Rank>
struct TensorView {
  const T* data = nullptr;
  std::size_t size = 0;
  std::array<std::uint64_t, Rank> shape{};

  TensorView() = default;
  TensorView(const T* buffer, std::size_t count,
             std::array<std::uint64_t, Rank> dimensions)
      : data(buffer), size(count), shape(dimensions) {}

  template <
      typename Element, std::size_t N,
      std::enable_if_t<
          std::rank_v<Element> + 1 == Rank &&
              std::is_same_v<const std::remove_all_extents_t<Element>, const T>,
          int> = 0>
  TensorView(const Element (&values)[N]) noexcept
      : size(sizeof(values) / sizeof(T)) {
    data = array_data_and_shape(values, shape.data());
  }

  template <std::size_t N, std::size_t R = Rank,
            std::enable_if_t<R == 1, int> = 0>
  TensorView(const std::array<T, N>& values)
      : TensorView(values.data(), N, {N}) {}

  template <std::size_t R = Rank, std::enable_if_t<R == 1, int> = 0>
  TensorView(const std::vector<T>& values)
      : TensorView(values.data(), values.size(), {values.size()}) {}

#ifdef __cpp_lib_mdspan
  template <typename Element, typename Extents, typename Layout,
            std::enable_if_t<Extents::rank() == Rank &&
                                 std::is_same_v<const Element, const T>,
                             int> = 0>
  TensorView(std::mdspan<Element, Extents, Layout> view) {
    size = 1;
    bool contiguous = true;
    for (std::size_t i = Rank; i-- > 0;) {
      shape[i] = view.extent(i);
      if (shape[i] > 1 && static_cast<std::uint64_t>(view.stride(i)) != size)
        contiguous = false;
      if (shape[i] &&
          size > (std::numeric_limits<std::size_t>::max)() / shape[i])
        throw std::length_error("FlatPPL input size overflows");
      size *= shape[i];
    }
    if (contiguous || !size) {
      data = view.data_handle();
      return;
    }
    allocate();
    std::array<std::size_t, Rank> index{};
    for (std::size_t i = 0; i < size; ++i) {
      (*packed_)[i] = view.data_handle()[std::apply(view.mapping(), index)];
      for (std::size_t d = Rank; d-- > 0;) {
        if (++index[d] < shape[d]) break;
        index[d] = 0;
      }
    }
  }
#endif

#ifdef FLATPPL_USE_EIGEN
  template <typename Derived,
            std::enable_if_t<(Rank == 1 || Rank == 2) &&
                                 std::is_same_v<typename Derived::Scalar, T>,
                             int> = 0>
  TensorView(const Eigen::MatrixBase<Derived>& matrix) {
    const auto& value = matrix.derived();
    size = static_cast<std::size_t>(value.size());
    if constexpr (Rank == 1) {
      if (value.rows() != 1 && value.cols() != 1)
        throw std::invalid_argument("FlatPPL expected a vector");
      shape = {size};
    } else {
      shape = {static_cast<std::uint64_t>(value.rows()),
               static_cast<std::uint64_t>(value.cols())};
    }
    if constexpr (Derived::Flags & Eigen::DirectAccessBit) {
      if ((value.rows() <= 1 || value.rowStride() == value.cols()) &&
          (value.cols() <= 1 || value.colStride() == 1)) {
        data = value.data();
        return;
      }
    }
    allocate();
    std::size_t i = 0;
    for (Eigen::Index row = 0; row < value.rows(); ++row)
      for (Eigen::Index col = 0; col < value.cols(); ++col)
        (*packed_)[i++] = value(row, col);
  }
#endif

  flatppl_tensor descriptor() const {
    if (size > (std::numeric_limits<std::size_t>::max)() / sizeof(T)) {
      throw std::length_error("FlatPPL input size overflows");
    }
    return {data, shape.data(), Rank, size * sizeof(T)};
  }

 private:
  // Most views borrow the caller's memory. Only non-contiguous or
  // column-major adapters need a packed copy, shared across view copies.
  std::shared_ptr<std::vector<T>> packed_;

  void allocate() {
    packed_ = std::make_shared<std::vector<T>>(size);
    data = packed_->data();
  }

  template <typename Element, std::size_t N>
  static const T* array_data_and_shape(const Element (&values)[N],
                                       std::uint64_t* extents) noexcept {
    *extents = N;
    if constexpr (std::is_array_v<Element>) {
      return array_data_and_shape(values[0], extents + 1);
    } else {
      return values;
    }
  }
};

template <typename T, std::size_t Columns>
struct MatrixView : TensorView<T, 2> {
  static_assert(Columns > 0);
  using TensorView<T, 2>::TensorView;

  MatrixView() = default;
  MatrixView(TensorView<T, 2> view) : TensorView<T, 2>(view) {}
  template <std::size_t Rows, std::size_t Width,
            std::enable_if_t<Width != Columns, int> = 0>
  MatrixView(const T (&)[Rows][Width]) = delete;

  MatrixView(const std::vector<T>& values)
      : TensorView<T, 2>(values.data(), values.size(),
                         {values.size() / Columns, Columns}) {}
  MatrixView(const std::vector<std::array<T, Columns>>& rows)
      : TensorView<T, 2>(rows.empty() ? nullptr : rows.front().data(),
                         rows.size() * Columns, {rows.size(), Columns}) {
    static_assert(sizeof(std::array<T, Columns>) == Columns * sizeof(T),
                  "FlatPPL requires densely packed matrix rows");
  }
};

// Keep converted views alive until the runtime consumes their descriptors.
template <typename Point, typename Range>
decltype(auto) point_views(const Range& points) {
  if constexpr (std::is_same_v<Range, std::vector<Point>>) {
    return (points);
  } else {
    return std::vector<Point>(std::begin(points), std::end(points));
  }
}

template <typename T, std::size_t Rank>
struct Tensor {
  std::vector<T> data;
  std::array<std::uint64_t, Rank> shape;
};

template <typename T>
flatppl_tensor scalar(const T& value) {
  return {&value, nullptr, 0, sizeof(T)};
}

template <typename T>
T read_scalar(const flatppl_tensor& value) {
  T result;
  std::memcpy(&result, value.data, sizeof(T));
  return result;
}

template <typename T, std::size_t Rank>
Tensor<T, Rank> read_tensor(const flatppl_tensor& value) {
  Tensor<T, Rank> result;
  std::copy_n(value.shape, Rank, result.shape.begin());
  result.data.resize(value.bytes / sizeof(T));
  if (value.bytes) {
    std::memcpy(result.data.data(), value.data, value.bytes);
  }
  return result;
}

class Library {
 public:
  explicit Library(const char* path) {
#ifdef _WIN32
    handle_ = LoadLibraryA(path);
    if (!handle_) throw std::runtime_error("could not load FlatPPL library");
#else
    handle_ = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!handle_) throw std::runtime_error(dlerror());
#endif
  }

  Library() = default;
  Library(const Library&) = delete;
  Library& operator=(const Library&) = delete;
  Library(Library&& other) noexcept
      : handle_(std::exchange(other.handle_, nullptr)) {}

  ~Library() {
    if (!handle_) return;
#ifdef _WIN32
    FreeLibrary(handle_);
#else
    dlclose(handle_);
#endif
  }

  template <typename Api = flatppl_model_api>
  const Api* api(const char* symbol) const {
    using Getter = const Api* (*)(void);
#ifdef _WIN32
    auto get_api = reinterpret_cast<Getter>(GetProcAddress(handle_, symbol));
#else
    auto get_api = reinterpret_cast<Getter>(dlsym(handle_, symbol));
#endif
    if (!get_api) throw std::runtime_error("FlatPPL model symbol missing");
    return get_api();
  }

 private:
#ifdef _WIN32
  HMODULE handle_ = nullptr;
#else
  void* handle_ = nullptr;
#endif
};

class Instance {
 public:
  Instance(const flatppl_model_api* api, Library library)
      : library_(std::move(library)), api_(api) {
    if (!api_ || api_->version != 1)
      throw std::runtime_error("wrong FlatPPL ABI version");
    char error[512] = {};
    if (api_->create(&context_, error, sizeof(error)))
      throw std::runtime_error(error);
  }

  Instance(const flatppl_query_api* api, Library library)
      : Instance(api ? &api->model : nullptr, std::move(library)) {
    batch_ = api->evaluate_batch;
  }

  Instance(const Instance&) = delete;
  Instance& operator=(const Instance&) = delete;
  Instance(Instance&& other) noexcept
      : library_(std::move(other.library_)),
        api_(other.api_),
        batch_(other.batch_),
        context_(std::exchange(other.context_, nullptr)) {}

  ~Instance() {
    if (context_) api_->destroy(context_);
  }

  const flatppl_tensor* evaluate(const flatppl_tensor* inputs,
                                 std::size_t count) {
    const flatppl_tensor* outputs = nullptr;
    char error[512] = {};
    if (api_->evaluate(context_, inputs, count, &outputs, error,
                       sizeof(error))) {
      throw std::runtime_error(error);
    }
    return outputs;
  }

  const flatppl_tensor* evaluate_batch(const flatppl_tensor* shared,
                                       std::size_t shared_count,
                                       const flatppl_tensor* points,
                                       std::size_t parameter_count,
                                       std::size_t point_count) {
    if (!batch_) throw std::runtime_error("FlatPPL model lacks batch support");
    const flatppl_tensor* outputs = nullptr;
    char error[512] = {};
    if (batch_(context_, shared, shared_count, points, parameter_count,
               point_count, &outputs, error, sizeof(error)))
      throw std::runtime_error(error);
    return outputs;
  }

 private:
  Library library_;
  const flatppl_model_api* api_;
  decltype(flatppl_query_api::evaluate_batch) batch_ = nullptr;
  void* context_ = nullptr;
};

}  // namespace flatppl
#endif
