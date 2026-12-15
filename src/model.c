#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "flatppl.h"
#include "iree/runtime/api.h"
#include "model_config.h"

extern const unsigned char flatppl_module[];
extern const size_t flatppl_module_size;

typedef struct {
  iree_runtime_instance_t* instance;
  iree_hal_device_t* device;
  iree_runtime_session_t* session;
  iree_runtime_call_t call;
  int call_initialized;
  flatppl_tensor* results;
  size_t result_count;
  flatppl_tensor single[OUTPUT_COUNT ? OUTPUT_COUNT : 1];
} model_context;

static void clear_results(model_context* model) {
  for (size_t i = 0; i < model->result_count; ++i) {
    free((void*)model->results[i].data);
    free((void*)model->results[i].shape);
    model->results[i] = (flatppl_tensor){0};
  }
  if (model->results != model->single) free(model->results);
  model->results = NULL;
  model->result_count = 0;
}

static void model_destroy(void* context) {
  model_context* model = context;
  if (!model) return;
  clear_results(model);
  if (model->call_initialized) iree_runtime_call_deinitialize(&model->call);
  iree_runtime_session_release(model->session);
  iree_hal_device_release(model->device);
  iree_runtime_instance_release(model->instance);
  free(model);
}

static int report(iree_status_t status, char* error, size_t capacity) {
  if (iree_status_is_ok(status)) return 0;
  if (error && capacity) {
    iree_host_size_t used = 0;
    if (!iree_status_format(status, capacity, error, &used)) {
      snprintf(error, capacity, "%s",
               iree_status_code_string(iree_status_code(status)));
    }
  }
  iree_status_ignore(status);
  return 1;
}

static iree_status_t initialize(model_context* model) {
  iree_allocator_t allocator = iree_allocator_system();
  iree_runtime_instance_options_t instance_options;
  iree_runtime_instance_options_initialize(&instance_options);
  iree_runtime_instance_options_use_all_available_drivers(&instance_options);
  IREE_RETURN_IF_ERROR(iree_runtime_instance_create(
      &instance_options, allocator, &model->instance));
  IREE_RETURN_IF_ERROR(iree_runtime_instance_try_create_default_device(
      model->instance, iree_make_cstring_view("local-sync"), &model->device));

  iree_runtime_session_options_t session_options;
  iree_runtime_session_options_initialize(&session_options);
  IREE_RETURN_IF_ERROR(iree_runtime_session_create_with_device(
      model->instance, &session_options, model->device, allocator,
      &model->session));
  IREE_RETURN_IF_ERROR(iree_runtime_session_append_bytecode_module_from_memory(
      model->session,
      iree_make_const_byte_span(flatppl_module, flatppl_module_size),
      iree_allocator_null()));
  IREE_RETURN_IF_ERROR(iree_runtime_call_initialize_by_name(
      model->session, iree_make_cstring_view(MODEL_ENTRY_POINT), &model->call));
  model->call_initialized = 1;
  return iree_ok_status();
}

static int model_create(void** context, char* error, size_t capacity) {
  if (!context)
    return report(iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                   "missing context pointer"),
                  error, capacity);
  *context = NULL;
  model_context* model = calloc(1, sizeof(*model));
  if (!model)
    return report(iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                                   "could not allocate context"),
                  error, capacity);
  if (report(initialize(model), error, capacity)) {
    model_destroy(model);
    return 1;
  }
  *context = model;
  return 0;
}

typedef struct {
  iree_hal_element_type_t iree_type;
  size_t bytes;
} element_type;

static const element_type elements[] = {
    [FLATPPL_F32] = {IREE_HAL_ELEMENT_TYPE_FLOAT_32, 4},
    [FLATPPL_F64] = {IREE_HAL_ELEMENT_TYPE_FLOAT_64, 8},
    [FLATPPL_I32] = {IREE_HAL_ELEMENT_TYPE_SINT_32, 4},
    [FLATPPL_I64] = {IREE_HAL_ELEMENT_TYPE_SINT_64, 8},
    [FLATPPL_U64] = {IREE_HAL_ELEMENT_TYPE_UINT_64, 8},
    [FLATPPL_BOOL] = {IREE_HAL_ELEMENT_TYPE_BOOL_8, 1},
};

static iree_status_t validate(const flatppl_field* field,
                              const flatppl_tensor* value) {
  if (value->rank != field->rank) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "%s: expected rank %zu, received %zu", field->name,
                            field->rank, value->rank);
  }
  if (value->rank && !value->shape) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "%s: missing shape",
                            field->name);
  }
  size_t bytes = elements[field->type].bytes;
  for (size_t axis = 0; axis < value->rank; ++axis) {
    uint64_t length = value->shape[axis];
    if (field->shape[axis] >= 0 && length != (uint64_t)field->shape[axis]) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "%s: expected %" PRId64
                              " on axis %zu, received %" PRIu64,
                              field->name, field->shape[axis], axis, length);
    }
    if (length > INT64_MAX) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "%s: length %" PRIu64
                              " on axis %zu exceeds int64",
                              field->name, length, axis);
    }
    if (length && bytes > SIZE_MAX / length) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "%s: size overflows", field->name);
    }
    bytes *= (size_t)length;
  }
  if (bytes != value->bytes) {
    size_t element_size = elements[field->type].bytes;
    if (field->rank == 2 && field->shape[1] > 0 &&
        value->bytes % element_size == 0) {
      size_t count = value->bytes / element_size;
      if (count % (uint64_t)field->shape[1] != 0) {
        return iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "%s: buffer length %zu is not a multiple of row width %" PRId64,
            field->name, count, field->shape[1]);
      }
    }
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "%s: shape requires %zu bytes, received %zu",
                            field->name, bytes, value->bytes);
  }
  if (bytes && !value->data) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "%s: missing data",
                            field->name);
  }
  return iree_ok_status();
}

static int64_t read_integer(const void* data, size_t bytes) {
  if (bytes == sizeof(int32_t)) {
    int32_t value;
    memcpy(&value, data, sizeof(value));
    return value;
  }
  int64_t value;
  memcpy(&value, data, sizeof(value));
  return value;
}

static iree_status_t make_input(model_context* model,
                                const flatppl_tensor* value, flatppl_type type,
                                iree_hal_buffer_view_t** view) {
  iree_hal_dim_t shape[MAX_RANK];
  for (size_t axis = 0; axis < value->rank; ++axis) {
    shape[axis] = (iree_hal_dim_t)value->shape[axis];
  }
  iree_hal_buffer_params_t params = {
      .type = IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL,
      .usage = IREE_HAL_BUFFER_USAGE_DEFAULT,
  };
  return iree_hal_buffer_view_allocate_buffer_copy(
      model->device, iree_runtime_session_device_allocator(model->session),
      value->rank, shape, elements[type].iree_type,
      IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, params,
      iree_make_const_byte_span(value->data, value->bytes), view);
}

static iree_status_t copy_result(model_context* model, flatppl_tensor* results,
                                 size_t index, iree_hal_buffer_view_t* view) {
  size_t rank = iree_hal_buffer_view_shape_rank(view);
  iree_device_size_t size = iree_hal_buffer_view_byte_length(view);
  if (rank != output_fields[index].rank || size > SIZE_MAX) {
    return iree_make_status(IREE_STATUS_INTERNAL,
                            "unexpected FlatPPL output shape");
  }
  size_t bytes = (size_t)size;
  uint64_t* shape = rank ? malloc(rank * sizeof(*shape)) : NULL;
  void* data = bytes ? malloc(bytes) : NULL;
  results[index] = (flatppl_tensor){data, shape, rank, bytes};
  if ((rank && !shape) || (bytes && !data)) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "could not allocate result");
  }
  const iree_hal_dim_t* dimensions = iree_hal_buffer_view_shape_dims(view);
  for (size_t axis = 0; axis < rank; ++axis) shape[axis] = dimensions[axis];
  IREE_RETURN_IF_ERROR(validate(&output_fields[index], &results[index]));
  if (!bytes) return iree_ok_status();
  return iree_hal_device_transfer_d2h(
      model->device, iree_hal_buffer_view_buffer(view), 0, data, bytes,
      IREE_HAL_TRANSFER_BUFFER_FLAG_DEFAULT, iree_infinite_timeout());
}

static const char* status_message(int64_t code) {
  switch (code) {
    case 1:
      return "index outside the selected axis";
    case 2:
      return "real value outside the target integer range";
    case 3:
      return "quantile probability outside [0, 1]";
    case 4:
      return "singular linear system";
    case 5:
      return "inverse-uniform variate outside [0, 1]";
    case 6:
      return "invalid random seed";
    case 7:
      return "invalid categorical probabilities or mixture weights";
    case 8:
      return "bin edges must strictly increase";
    case 9:
      return "distribution parameter outside its declared value set";
    default:
      return "unknown runtime error";
  }
}

static iree_status_t check_model_status(model_context* model) {
  if (MODEL_STATUS_BYTES == 0) return iree_ok_status();
  iree_hal_buffer_view_t* view = NULL;
  IREE_RETURN_IF_ERROR(
      iree_runtime_call_outputs_pop_front_buffer_view(&model->call, &view));
  unsigned char bytes[sizeof(int64_t)];
  iree_status_t transfer = iree_hal_device_transfer_d2h(
      model->device, iree_hal_buffer_view_buffer(view), 0, bytes,
      MODEL_STATUS_BYTES, IREE_HAL_TRANSFER_BUFFER_FLAG_DEFAULT,
      iree_infinite_timeout());
  iree_hal_buffer_view_release(view);
  IREE_RETURN_IF_ERROR(transfer);
  int64_t code = read_integer(bytes, MODEL_STATUS_BYTES);
  return code ? iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                 "FlatPPL model status %" PRId64 ": %s", code,
                                 status_message(code))
              : iree_ok_status();
}

static iree_status_t evaluate(model_context* model,
                              const flatppl_tensor* inputs,
                              iree_hal_buffer_view_t** shared,
                              flatppl_tensor* results) {
  for (size_t i = 0; i < INPUT_COUNT; ++i) {
    IREE_RETURN_IF_ERROR(validate(&input_fields[i], &inputs[i]));
  }
  for (size_t i = 0; i < INPUT_COUNT; ++i) {
    for (size_t axis = 0; axis < inputs[i].rank; ++axis) {
      int index = extent_inputs[i][axis];
      if (index < 0) continue;
      const flatppl_tensor* count = &inputs[index];
      int64_t expected = read_integer(count->data, count->bytes);
      uint64_t actual = inputs[i].shape[axis];
      if (expected >= 0 && (uint64_t)expected == actual) continue;
      if (axis == 0) {
        return iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "%s: leading dimension is %" PRIu64 ", %s is %" PRId64,
            input_fields[i].name, actual, input_fields[index].name, expected);
      }
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "%s: dimension on axis %zu is %" PRIu64
                              ", %s is %" PRId64,
                              input_fields[i].name, axis, actual,
                              input_fields[index].name, expected);
    }
    iree_hal_buffer_view_t* view = shared ? shared[i] : NULL;
    if (!view) {
      IREE_RETURN_IF_ERROR(
          make_input(model, &inputs[i], input_fields[i].type, &view));
      if (shared && !parameter_inputs[i]) shared[i] = view;
    }
    iree_status_t status =
        iree_runtime_call_inputs_push_back_buffer_view(&model->call, view);
    if (!shared || parameter_inputs[i]) iree_hal_buffer_view_release(view);
    IREE_RETURN_IF_ERROR(status);
  }
  IREE_RETURN_IF_ERROR(iree_runtime_call_invoke(&model->call, 0));
  for (size_t i = 0; i < OUTPUT_COUNT; ++i) {
    iree_hal_buffer_view_t* view = NULL;
    IREE_RETURN_IF_ERROR(
        iree_runtime_call_outputs_pop_front_buffer_view(&model->call, &view));
    iree_status_t status = copy_result(model, results, i, view);
    iree_hal_buffer_view_release(view);
    IREE_RETURN_IF_ERROR(status);
  }
  return check_model_status(model);
}

static int model_evaluate(void* context, const flatppl_tensor* inputs,
                          size_t count, const flatppl_tensor** outputs,
                          char* error, size_t capacity) {
  if (!outputs)
    return report(iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                   "missing outputs pointer"),
                  error, capacity);
  *outputs = NULL;
  model_context* model = context;
  if (!model)
    return report(
        iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "missing context"),
        error, capacity);
  clear_results(model);
  if (count != INPUT_COUNT || (count && !inputs)) {
    return report(
        iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "wrong input count"),
        error, capacity);
  }
  model->results = model->single;
  model->result_count = OUTPUT_COUNT;
  iree_status_t status = evaluate(model, inputs, NULL, model->results);
  iree_runtime_call_reset(&model->call);
  if (report(status, error, capacity)) {
    clear_results(model);
    return 1;
  }
  *outputs = model->results;
  return 0;
}

static int model_evaluate_batch(void* context, const flatppl_tensor* shared,
                                size_t shared_count,
                                const flatppl_tensor* points,
                                size_t parameter_count, size_t point_count,
                                const flatppl_tensor** outputs, char* error,
                                size_t capacity) {
  model_context* model = context;
  if (outputs) *outputs = NULL;
  if (!model || !outputs || shared_count != INPUT_COUNT - PARAMETER_COUNT ||
      parameter_count != PARAMETER_COUNT || (shared_count && !shared) ||
      (parameter_count && point_count && !points) ||
      (parameter_count &&
       point_count > SIZE_MAX / sizeof(flatppl_tensor) / parameter_count) ||
      point_count > SIZE_MAX / sizeof(flatppl_tensor) / OUTPUT_COUNT) {
    return report(
        iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "invalid batch inputs"),
        error, capacity);
  }
  clear_results(model);
  if (!point_count) return 0;
  model->results = calloc(point_count * OUTPUT_COUNT, sizeof(flatppl_tensor));
  if (!model->results)
    return report(iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                                   "could not allocate batch results"),
                  error, capacity);
  model->result_count = point_count * OUTPUT_COUNT;
  iree_hal_buffer_view_t* views[INPUT_COUNT ? INPUT_COUNT : 1] = {0};
  flatppl_tensor inputs[INPUT_COUNT ? INPUT_COUNT : 1];
  iree_status_t status = iree_ok_status();
  for (size_t p = 0; p < point_count; ++p) {
    size_t fixed = 0;
    for (size_t i = 0; i < INPUT_COUNT; ++i) {
      inputs[i] = parameter_inputs[i] ? *points++ : shared[fixed++];
    }
    status = evaluate(model, inputs, views, model->results + p * OUTPUT_COUNT);
    iree_runtime_call_reset(&model->call);
    if (!iree_status_is_ok(status)) {
      status = iree_status_annotate_f(status, "batch point %zu", p);
      break;
    }
  }
  for (size_t i = 0; i < INPUT_COUNT; ++i)
    iree_hal_buffer_view_release(views[i]);
  if (report(status, error, capacity)) {
    clear_results(model);
    return 1;
  }
  *outputs = model->results;
  return 0;
}

static const flatppl_query_api api = {{
                                          1,
                                          INPUT_COUNT,
                                          input_fields,
                                          OUTPUT_COUNT,
                                          output_fields,
                                          model_create,
                                          model_evaluate,
                                          model_destroy,
                                      },
                                      model_evaluate_batch};

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif

EXPORT const flatppl_query_api* MODEL_SYMBOL(void) { return &api; }
EXPORT const flatppl_model_api* flatppl_model_api_v1(void) {
  return &api.model;
}
