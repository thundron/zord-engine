#ifndef ZORD_ABI_H
#define ZORD_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Host-side Zord ABI declarations, version 1. This header does not ship a
 * library or implementations of these symbols. It has no frontend dependency.
 * Wire payload schemas and the set of supported backends will be documented
 * when a corresponding library is shipped.
 *
 * Pass ZORD_ABI_VERSION to every status-returning function. A library rejects
 * versions it does not support with ZORD_STATUS_ABI_MISMATCH. ABI versioning
 * covers the native calling convention and layouts; payload versions are
 * independent. Status 0 means success; treat unrecognized nonzero statuses as
 * failure. Statuses do not encode errno or backend-specific error codes.
 */
#define ZORD_ABI_VERSION UINT32_C(1)
typedef uint32_t zord_status;
enum {
    ZORD_STATUS_OK = 0,
    ZORD_STATUS_ABI_MISMATCH = 1,
    ZORD_STATUS_INVALID_ARGUMENT = 2,
    ZORD_STATUS_UNSUPPORTED = 3,
    ZORD_STATUS_OUT_OF_MEMORY = 4,
    ZORD_STATUS_BACKEND_ERROR = 5
};

/* A byte span carrying a versioned payload. Its format is determined by the
 * parameter/result the span occupies (graph IR, probe report, inspection
 * report, or placement plan). version describes that payload's encoding and
 * schema. A data pointer may be NULL only if size is zero.
 */
typedef struct zord_payload {
    const uint8_t *data;
    size_t size;
    uint32_t version;
} zord_payload;

typedef struct zord_graph zord_graph;

typedef struct zord_input {
    const void *data;
    size_t size;
} zord_input;

typedef struct zord_output {
    void *data;
    size_t size;
} zord_output;

/* All calls are synchronous. Inputs and their backing storage are borrowed
 * only until the call returns; in particular a compiled graph does not borrow
 * its input IR or placement plan. A non-NULL out-parameter is required for
 * each result. On success it receives a library-owned allocation; on error
 * it is set to NULL. Release each returned result exactly once with zord_free
 * from the same library instance. A result payload's bytes are read-only and
 * live until the payload is freed; never free its data pointer separately.
 */

/* Discover available devices and report capabilities and their provenance. */
zord_status zord_probe(uint32_t abi_version, zord_payload **out_topology);

/* Inspect serialized Zord IR without executing it. The report includes the
 * graph's host input/output signature in binding order.
 */
zord_status zord_inspect(uint32_t abi_version, const zord_payload *graph_ir,
                         zord_payload **out_report);

/* Plan placement of graph work using a topology report from zord_probe. */
zord_status zord_plan_placement(uint32_t abi_version,
                                const zord_payload *graph_ir,
                                const zord_payload *topology,
                                zord_payload **out_plan);

/* Compile a graph for the supplied plan, or for library-selected placement
 * when placement is NULL.
 */
zord_status zord_compile_graph(uint32_t abi_version,
                               const zord_payload *graph_ir,
                               const zord_payload *placement,
                               zord_graph **out_graph);

/* Bind caller-owned host buffers in graph signature order and return after
 * execution and readback. The graph signature defines each tensor's byte
 * size, element type, shape and layout. Each count must match the signature;
 * NULL arrays or data pointers are allowed only for zero counts or sizes.
 * Input and output storage must not overlap. On failure, contents of output
 * buffers are unspecified. Serialize execution on the same graph and do not
 * free a graph while any call uses it.
 */
zord_status zord_execute(uint32_t abi_version, zord_graph *graph,
                         const zord_input *inputs, size_t input_count,
                         const zord_output *outputs, size_t output_count);

/* Accepts only NULL (a no-op) or a live top-level result from this library. */
void zord_free(void *result);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* ZORD_ABI_H */
