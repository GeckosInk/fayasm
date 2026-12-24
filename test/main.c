#include "fa_runtime.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>

#ifndef PATH_MAX
#define PATH_MAX 1024
#endif

typedef struct {
    uint8_t* data;
    size_t size;
    size_t capacity;
} ByteBuffer;

typedef struct {
    const uint8_t* param_types;
    uint32_t param_count;
    const uint8_t* result_types;
    uint32_t result_count;
} TypeSpec;

typedef int (*TestFn)(void);

typedef struct {
    const char* name;
    const char* area;
    const char* hint;
    TestFn fn;
} TestCase;

typedef struct {
    int calls;
    int status;
} TrapState;

typedef struct {
    uint8_t* opcodes;
    size_t count;
} TestJitBlob;

#define TEST_JIT_BLOB_SLOTS 16U

typedef struct {
    uint8_t* memory_blob;
    size_t memory_blob_size;
    int memory_spill_calls;
    int memory_load_calls;
    TestJitBlob jit_blobs[TEST_JIT_BLOB_SLOTS];
    int jit_spill_calls;
    int jit_load_calls;
    int trap_calls;
    uint32_t trap_target_function;
} OffloadState;

static int trap_handler(fa_Runtime* runtime, uint32_t function_index, void* user_data) {
    (void)runtime;
    (void)function_index;
    TrapState* state = (TrapState*)user_data;
    if (state) {
        state->calls += 1;
        return state->status;
    }
    return FA_RUNTIME_ERR_TRAP;
}

static void offload_state_free(OffloadState* state) {
    if (!state) {
        return;
    }
    free(state->memory_blob);
    state->memory_blob = NULL;
    state->memory_blob_size = 0;
    for (size_t i = 0; i < TEST_JIT_BLOB_SLOTS; ++i) {
        free(state->jit_blobs[i].opcodes);
        state->jit_blobs[i].opcodes = NULL;
        state->jit_blobs[i].count = 0;
    }
}

static int offload_jit_spill_hook(fa_Runtime* runtime,
                                  uint32_t function_index,
                                  const fa_JitProgram* program,
                                  size_t program_bytes,
                                  void* user_data) {
    (void)runtime;
    (void)program_bytes;
    OffloadState* state = (OffloadState*)user_data;
    if (!state || !program || !program->ops || program->count == 0) {
        return FA_RUNTIME_ERR_INVALID_ARGUMENT;
    }
    if (function_index >= TEST_JIT_BLOB_SLOTS) {
        return FA_RUNTIME_ERR_INVALID_ARGUMENT;
    }
    TestJitBlob* blob = &state->jit_blobs[function_index];
    uint8_t* opcodes = (uint8_t*)calloc(program->count, sizeof(uint8_t));
    if (!opcodes) {
        return FA_RUNTIME_ERR_OUT_OF_MEMORY;
    }
    size_t opcode_count = 0;
    if (!fa_jit_program_export_opcodes(program, opcodes, program->count, &opcode_count) ||
        opcode_count != program->count) {
        free(opcodes);
        return FA_RUNTIME_ERR_TRAP;
    }
    free(blob->opcodes);
    blob->opcodes = opcodes;
    blob->count = opcode_count;
    state->jit_spill_calls += 1;
    return FA_RUNTIME_OK;
}

static int offload_jit_load_hook(fa_Runtime* runtime,
                                 uint32_t function_index,
                                 fa_JitProgram* program_out,
                                 void* user_data) {
    (void)runtime;
    OffloadState* state = (OffloadState*)user_data;
    if (!state || !program_out) {
        return FA_RUNTIME_ERR_INVALID_ARGUMENT;
    }
    if (function_index >= TEST_JIT_BLOB_SLOTS) {
        return FA_RUNTIME_ERR_INVALID_ARGUMENT;
    }
    const TestJitBlob* blob = &state->jit_blobs[function_index];
    if (!blob->opcodes || blob->count == 0) {
        return FA_RUNTIME_ERR_STREAM;
    }
    if (!fa_jit_program_import_opcodes(blob->opcodes, blob->count, program_out)) {
        return FA_RUNTIME_ERR_TRAP;
    }
    state->jit_load_calls += 1;
    return FA_RUNTIME_OK;
}

static int offload_memory_spill_hook(fa_Runtime* runtime,
                                     uint32_t memory_index,
                                     const fa_RuntimeMemory* memory,
                                     void* user_data) {
    (void)runtime;
    (void)memory_index;
    OffloadState* state = (OffloadState*)user_data;
    if (!state || !memory || !memory->data || memory->size_bytes == 0) {
        return FA_RUNTIME_ERR_INVALID_ARGUMENT;
    }
    if (memory->size_bytes > SIZE_MAX) {
        return FA_RUNTIME_ERR_UNSUPPORTED;
    }
    size_t size = (size_t)memory->size_bytes;
    uint8_t* blob = (uint8_t*)realloc(state->memory_blob, size);
    if (!blob) {
        return FA_RUNTIME_ERR_OUT_OF_MEMORY;
    }
    memcpy(blob, memory->data, size);
    state->memory_blob = blob;
    state->memory_blob_size = size;
    state->memory_spill_calls += 1;
    return FA_RUNTIME_OK;
}

static int offload_memory_load_hook(fa_Runtime* runtime,
                                    uint32_t memory_index,
                                    fa_RuntimeMemory* memory,
                                    void* user_data) {
    (void)memory_index;
    OffloadState* state = (OffloadState*)user_data;
    if (!runtime || !state || !memory || memory->size_bytes == 0) {
        return FA_RUNTIME_ERR_INVALID_ARGUMENT;
    }
    if (!state->memory_blob || state->memory_blob_size != memory->size_bytes) {
        return FA_RUNTIME_ERR_STREAM;
    }
    if (memory->size_bytes > (uint64_t)INT_MAX) {
        return FA_RUNTIME_ERR_UNSUPPORTED;
    }
    uint8_t* data = (uint8_t*)runtime->malloc((int)memory->size_bytes);
    if (!data) {
        return FA_RUNTIME_ERR_OUT_OF_MEMORY;
    }
    memcpy(data, state->memory_blob, state->memory_blob_size);
    memory->data = data;
    state->memory_load_calls += 1;
    return FA_RUNTIME_OK;
}

static int offload_trap_jit_load_handler(fa_Runtime* runtime, uint32_t function_index, void* user_data) {
    OffloadState* state = (OffloadState*)user_data;
    if (!state) {
        return FA_RUNTIME_ERR_INVALID_ARGUMENT;
    }
    state->trap_calls += 1;
    if (function_index != state->trap_target_function) {
        return FA_RUNTIME_OK;
    }
    return fa_Runtime_jitLoadProgram(runtime, function_index);
}

/* Captures the result of round-tripping a real JIT program through the shared
   versioned spill envelope from inside a live runtime spill hook. */
typedef struct {
    int spill_calls;
    int validation_ok;
    uint8_t header_magic_ok;
    size_t blob_size;
    size_t opcode_count;
} SpillEnvelopeState;

static int spill_envelope_jit_hook(fa_Runtime* runtime,
                                   uint32_t function_index,
                                   const fa_JitProgram* program,
                                   size_t program_bytes,
                                   void* user_data) {
    (void)runtime;
    (void)function_index;
    (void)program_bytes;
    SpillEnvelopeState* st = (SpillEnvelopeState*)user_data;
    if (!st || !program || program->count == 0) {
        return FA_RUNTIME_ERR_INVALID_ARGUMENT;
    }
    st->spill_calls += 1;
    st->validation_ok = 0;

    size_t needed = fa_jit_program_serialized_size(program);
    if (needed == 0) {
        return FA_RUNTIME_ERR_TRAP;
    }
    uint8_t* blob = (uint8_t*)malloc(needed);
    if (!blob) {
        return FA_RUNTIME_ERR_OUT_OF_MEMORY;
    }
    size_t written = 0;
    if (!fa_jit_program_serialize(program, blob, needed, &written) || written != needed) {
        free(blob);
        return FA_RUNTIME_ERR_TRAP;
    }
    st->blob_size = written;
    st->header_magic_ok = (fa_spill_get_u32(blob) == FA_SPILL_MAGIC) ? 1u : 0u;

    fa_JitProgram restored = {0};
    fa_jit_program_init(&restored);
    int ok = 1;
    uint8_t* orig_ops = (uint8_t*)malloc(program->count);
    uint8_t* new_ops = NULL;
    if (!fa_jit_program_deserialize(blob, written, &restored) ||
        restored.count != program->count) {
        ok = 0;
    } else {
        new_ops = (uint8_t*)malloc(restored.count);
        size_t oc = 0;
        size_t nc = 0;
        if (!orig_ops || !new_ops ||
            !fa_jit_program_export_opcodes(program, orig_ops, program->count, &oc) ||
            !fa_jit_program_export_opcodes(&restored, new_ops, restored.count, &nc) ||
            oc != nc || memcmp(orig_ops, new_ops, oc) != 0) {
            ok = 0;
        }
        /* Microcode must have been rebuilt from the persisted opcode stream. */
        for (size_t i = 0; ok && i < restored.count; ++i) {
            if (restored.ops[i].step_count == 0) {
                ok = 0;
            }
        }
        st->opcode_count = restored.count;
    }
    free(orig_ops);
    free(new_ops);
    fa_jit_program_free(&restored);
    free(blob);

    st->validation_ok = ok;
    return ok ? FA_RUNTIME_OK : FA_RUNTIME_ERR_TRAP;
}

static int host_add(fa_Runtime* runtime, const fa_RuntimeHostCall* call, void* user_data) {
    (void)runtime;
    (void)user_data;
    if (!fa_RuntimeHostCall_expect(call, 2, 1)) {
        return FA_RUNTIME_ERR_TRAP;
    }
    i32 lhs = 0;
    i32 rhs = 0;
    if (!fa_RuntimeHostCall_arg_i32(call, 0, &lhs) ||
        !fa_RuntimeHostCall_arg_i32(call, 1, &rhs)) {
        return FA_RUNTIME_ERR_TRAP;
    }
    if (!fa_RuntimeHostCall_set_i32(call, 0, lhs + rhs)) {
        return FA_RUNTIME_ERR_TRAP;
    }
    return FA_RUNTIME_OK;
}

static const uint8_t kResultI32[] = { VALTYPE_I32 };
static const uint8_t kResultI64[] = { VALTYPE_I64 };
static const uint8_t kResultF32[] = { VALTYPE_F32 };
static const uint8_t kResultF64[] = { VALTYPE_F64 };

static void bb_free(ByteBuffer* buffer) {
    if (!buffer) {
        return;
    }
    free(buffer->data);
    buffer->data = NULL;
    buffer->size = 0;
    buffer->capacity = 0;
}

static void bb_reset(ByteBuffer* buffer) {
    if (!buffer) {
        return;
    }
    buffer->size = 0;
}

static int bb_reserve(ByteBuffer* buffer, size_t extra) {
    if (!buffer) {
        return 0;
    }
    if (buffer->size + extra <= buffer->capacity) {
        return 1;
    }
    size_t new_capacity = buffer->capacity ? buffer->capacity * 2U : 64U;
    while (new_capacity < buffer->size + extra) {
        new_capacity *= 2U;
    }
    uint8_t* next = (uint8_t*)realloc(buffer->data, new_capacity);
    if (!next) {
        return 0;
    }
    buffer->data = next;
    buffer->capacity = new_capacity;
    return 1;
}

static int bb_write_byte(ByteBuffer* buffer, uint8_t value) {
    if (!bb_reserve(buffer, 1)) {
        return 0;
    }
    buffer->data[buffer->size++] = value;
    return 1;
}

static int bb_write_bytes(ByteBuffer* buffer, const uint8_t* data, size_t length) {
    if (!buffer || (!data && length > 0)) {
        return 0;
    }
    if (!bb_reserve(buffer, length)) {
        return 0;
    }
    memcpy(buffer->data + buffer->size, data, length);
    buffer->size += length;
    return 1;
}

static int bb_write_uleb(ByteBuffer* buffer, uint32_t value);

static int bb_write_string(ByteBuffer* buffer, const char* value) {
    if (!buffer || !value) {
        return 0;
    }
    const size_t len = strlen(value);
    if (!bb_write_uleb(buffer, (uint32_t)len)) {
        return 0;
    }
    return bb_write_bytes(buffer, (const uint8_t*)value, len);
}

static int bb_write_uleb(ByteBuffer* buffer, uint32_t value) {
    do {
        uint8_t byte = (uint8_t)(value & 0x7F);
        value >>= 7;
        if (value != 0) {
            byte |= 0x80;
        }
        if (!bb_write_byte(buffer, byte)) {
            return 0;
        }
    } while (value != 0);
    return 1;
}

static int bb_write_uleb64(ByteBuffer* buffer, uint64_t value) {
    do {
        uint8_t byte = (uint8_t)(value & 0x7F);
        value >>= 7;
        if (value != 0) {
            byte |= 0x80;
        }
        if (!bb_write_byte(buffer, byte)) {
            return 0;
        }
    } while (value != 0);
    return 1;
}

static void test_set_env(const char* name, const char* value) {
    if (!name) {
        return;
    }
#if defined(_WIN32)
    if (!value) {
        _putenv_s(name, "");
    } else {
        _putenv_s(name, value);
    }
#else
    if (!value) {
        unsetenv(name);
    } else {
        setenv(name, value, 1);
    }
#endif
}

static int bb_write_f32(ByteBuffer* buffer, float value) {
    uint8_t bytes[sizeof(value)];
    memcpy(bytes, &value, sizeof(value));
    return bb_write_bytes(buffer, bytes, sizeof(bytes));
}

static int bb_write_f64(ByteBuffer* buffer, double value) {
    uint8_t bytes[sizeof(value)];
    memcpy(bytes, &value, sizeof(value));
    return bb_write_bytes(buffer, bytes, sizeof(bytes));
}

static int bb_write_sleb32(ByteBuffer* buffer, int32_t value) {
    int more = 1;
    while (more) {
        uint8_t byte = (uint8_t)(value & 0x7F);
        const int32_t sign = value >> 31;
        value >>= 7;
        if ((value == sign) && ((byte & 0x40) == (sign & 0x40))) {
            more = 0;
        } else {
            byte |= 0x80;
        }
        if (!bb_write_byte(buffer, byte)) {
            return 0;
        }
    }
    return 1;
}

static int append_section(ByteBuffer* module, uint8_t section_id, const ByteBuffer* payload) {
    if (!module || !payload) {
        return 0;
    }
    return bb_write_byte(module, section_id) &&
        bb_write_uleb(module, (uint32_t)payload->size) &&
        bb_write_bytes(module, payload->data, payload->size);
}

static int build_module(ByteBuffer* module,
                        const uint8_t* const* bodies,
                        const size_t* body_sizes,
                        size_t func_count,
                        int with_memory,
                        uint32_t memory_initial_pages,
                        int memory_has_max,
                        uint32_t memory_max_pages,
                        const uint8_t* result_types,
                        uint32_t result_count,
                        const uint8_t* param_types,
                        uint32_t param_count) {
    if (!module || !bodies || !body_sizes || func_count == 0) {
        return 0;
    }
    if (result_count > 0 && !result_types) {
        return 0;
    }
    if (param_count > 0 && !param_types) {
        return 0;
    }
    bb_reset(module);
    const uint8_t header[] = {0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00};
    if (!bb_write_bytes(module, header, sizeof(header))) {
        return 0;
    }

    ByteBuffer payload = {0};

    // Type section: one empty function signature.
    bb_write_uleb(&payload, 1);
    bb_write_byte(&payload, 0x60);
    bb_write_uleb(&payload, param_count);
    for (uint32_t i = 0; i < param_count; ++i) {
        bb_write_byte(&payload, param_types[i]);
    }
    bb_write_uleb(&payload, result_count);
    for (uint32_t i = 0; i < result_count; ++i) {
        bb_write_byte(&payload, result_types[i]);
    }
    if (!append_section(module, SECTION_TYPE, &payload)) {
        bb_free(&payload);
        return 0;
    }

    // Function section: all functions use type 0.
    bb_reset(&payload);
    bb_write_uleb(&payload, (uint32_t)func_count);
    for (size_t i = 0; i < func_count; ++i) {
        bb_write_uleb(&payload, 0);
    }
    if (!append_section(module, SECTION_FUNCTION, &payload)) {
        bb_free(&payload);
        return 0;
    }

    if (with_memory) {
        bb_reset(&payload);
        bb_write_uleb(&payload, 1);
        uint8_t flags = memory_has_max ? 0x01 : 0x00;
        bb_write_byte(&payload, flags);
        bb_write_uleb(&payload, memory_initial_pages);
        if (memory_has_max) {
            bb_write_uleb(&payload, memory_max_pages);
        }
        if (!append_section(module, SECTION_MEMORY, &payload)) {
            bb_free(&payload);
            return 0;
        }
    }

    // Code section.
    bb_reset(&payload);
    bb_write_uleb(&payload, (uint32_t)func_count);
    for (size_t i = 0; i < func_count; ++i) {
        const uint32_t body_size = (uint32_t)(body_sizes[i] + 1U);
        bb_write_uleb(&payload, body_size);
        bb_write_uleb(&payload, 0);
        bb_write_bytes(&payload, bodies[i], body_sizes[i]);
    }
    if (!append_section(module, SECTION_CODE, &payload)) {
        bb_free(&payload);
        return 0;
    }

    bb_free(&payload);
    return 1;
}

static int build_module_with_locals(ByteBuffer* module,
                                    const uint8_t* const* bodies,
                                    const size_t* body_sizes,
                                    const uint8_t* const* locals,
                                    const size_t* locals_sizes,
                                    size_t func_count,
                                    const ByteBuffer* imports_payload,
                                    const ByteBuffer* globals_payload,
                                    int with_memory,
                                    uint32_t memory_initial_pages,
                                    int memory_has_max,
                                    uint32_t memory_max_pages,
                                    const uint8_t* result_types,
                                    uint32_t result_count,
                                    const uint8_t* param_types,
                                    uint32_t param_count) {
    if (!module || !bodies || !body_sizes || func_count == 0) {
        return 0;
    }
    if (result_count > 0 && !result_types) {
        return 0;
    }
    if (param_count > 0 && !param_types) {
        return 0;
    }
    bb_reset(module);
    const uint8_t header[] = {0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00};
    if (!bb_write_bytes(module, header, sizeof(header))) {
        return 0;
    }

    ByteBuffer payload = {0};

    // Type section: one empty function signature.
    bb_write_uleb(&payload, 1);
    bb_write_byte(&payload, 0x60);
    bb_write_uleb(&payload, param_count);
    for (uint32_t i = 0; i < param_count; ++i) {
        bb_write_byte(&payload, param_types[i]);
    }
    bb_write_uleb(&payload, result_count);
    for (uint32_t i = 0; i < result_count; ++i) {
        bb_write_byte(&payload, result_types[i]);
    }
    if (!append_section(module, SECTION_TYPE, &payload)) {
        bb_free(&payload);
        return 0;
    }

    if (imports_payload && imports_payload->size > 0) {
        if (!append_section(module, SECTION_IMPORT, imports_payload)) {
            bb_free(&payload);
            return 0;
        }
    }

    // Function section: all functions use type 0.
    bb_reset(&payload);
    bb_write_uleb(&payload, (uint32_t)func_count);
    for (size_t i = 0; i < func_count; ++i) {
        bb_write_uleb(&payload, 0);
    }
    if (!append_section(module, SECTION_FUNCTION, &payload)) {
        bb_free(&payload);
        return 0;
    }

    if (with_memory) {
        bb_reset(&payload);
        bb_write_uleb(&payload, 1);
        uint8_t flags = memory_has_max ? 0x01 : 0x00;
        bb_write_byte(&payload, flags);
        bb_write_uleb(&payload, memory_initial_pages);
        if (memory_has_max) {
            bb_write_uleb(&payload, memory_max_pages);
        }
        if (!append_section(module, SECTION_MEMORY, &payload)) {
            bb_free(&payload);
            return 0;
        }
    }

    if (globals_payload && globals_payload->size > 0) {
        if (!append_section(module, SECTION_GLOBAL, globals_payload)) {
            bb_free(&payload);
            return 0;
        }
    }

    // Code section.
    bb_reset(&payload);
    bb_write_uleb(&payload, (uint32_t)func_count);
    const uint8_t empty_locals = 0;
    for (size_t i = 0; i < func_count; ++i) {
        const uint8_t* locals_bytes = (locals && locals_sizes && locals_sizes[i] > 0) ? locals[i] : &empty_locals;
        const size_t locals_size = (locals && locals_sizes && locals_sizes[i] > 0) ? locals_sizes[i] : 1U;
        const uint32_t body_size = (uint32_t)(locals_size + body_sizes[i]);
        bb_write_uleb(&payload, body_size);
        bb_write_bytes(&payload, locals_bytes, locals_size);
        bb_write_bytes(&payload, bodies[i], body_sizes[i]);
    }
    if (!append_section(module, SECTION_CODE, &payload)) {
        bb_free(&payload);
        return 0;
    }

    bb_free(&payload);
    return 1;
}

static int build_module_with_custom_memory(ByteBuffer* module,
                                           const uint8_t* const* bodies,
                                           const size_t* body_sizes,
                                           size_t func_count,
                                           const ByteBuffer* memory_payload,
                                           const uint8_t* result_types,
                                           uint32_t result_count,
                                           const uint8_t* param_types,
                                           uint32_t param_count) {
    if (!module || !bodies || !body_sizes || func_count == 0) {
        return 0;
    }
    if (result_count > 0 && !result_types) {
        return 0;
    }
    if (param_count > 0 && !param_types) {
        return 0;
    }
    bb_reset(module);
    const uint8_t header[] = {0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00};
    if (!bb_write_bytes(module, header, sizeof(header))) {
        return 0;
    }

    ByteBuffer payload = {0};

    // Type section: one function signature.
    bb_write_uleb(&payload, 1);
    bb_write_byte(&payload, 0x60);
    bb_write_uleb(&payload, param_count);
    for (uint32_t i = 0; i < param_count; ++i) {
        bb_write_byte(&payload, param_types[i]);
    }
    bb_write_uleb(&payload, result_count);
    for (uint32_t i = 0; i < result_count; ++i) {
        bb_write_byte(&payload, result_types[i]);
    }
    if (!append_section(module, SECTION_TYPE, &payload)) {
        bb_free(&payload);
        return 0;
    }

    // Function section: all functions use type 0.
    bb_reset(&payload);
    bb_write_uleb(&payload, (uint32_t)func_count);
    for (size_t i = 0; i < func_count; ++i) {
        bb_write_uleb(&payload, 0);
    }
    if (!append_section(module, SECTION_FUNCTION, &payload)) {
        bb_free(&payload);
        return 0;
    }

    if (memory_payload && memory_payload->size > 0) {
        if (!append_section(module, SECTION_MEMORY, memory_payload)) {
            bb_free(&payload);
            return 0;
        }
    }

    // Code section.
    bb_reset(&payload);
    bb_write_uleb(&payload, (uint32_t)func_count);
    for (size_t i = 0; i < func_count; ++i) {
        const uint32_t body_size = (uint32_t)(body_sizes[i] + 1U);
        bb_write_uleb(&payload, body_size);
        bb_write_uleb(&payload, 0);
        bb_write_bytes(&payload, bodies[i], body_sizes[i]);
    }
    if (!append_section(module, SECTION_CODE, &payload)) {
        bb_free(&payload);
        return 0;
    }

    bb_free(&payload);
    return 1;
}

static int build_module_with_sections(ByteBuffer* module,
                                      const uint8_t* const* bodies,
                                      const size_t* body_sizes,
                                      size_t func_count,
                                      const ByteBuffer* table_payload,
                                      const ByteBuffer* memory_payload,
                                      const ByteBuffer* element_payload,
                                      const ByteBuffer* data_payload,
                                      const uint8_t* result_types,
                                      uint32_t result_count,
                                      const uint8_t* param_types,
                                      uint32_t param_count) {
    if (!module || !bodies || !body_sizes || func_count == 0) {
        return 0;
    }
    if (result_count > 0 && !result_types) {
        return 0;
    }
    if (param_count > 0 && !param_types) {
        return 0;
    }

    bb_reset(module);
    const uint8_t header[] = {0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00};
    if (!bb_write_bytes(module, header, sizeof(header))) {
        return 0;
    }

    ByteBuffer payload = {0};

    // Type section: one function signature.
    bb_write_uleb(&payload, 1);
    bb_write_byte(&payload, 0x60);
    bb_write_uleb(&payload, param_count);
    for (uint32_t i = 0; i < param_count; ++i) {
        bb_write_byte(&payload, param_types[i]);
    }
    bb_write_uleb(&payload, result_count);
    for (uint32_t i = 0; i < result_count; ++i) {
        bb_write_byte(&payload, result_types[i]);
    }
    if (!append_section(module, SECTION_TYPE, &payload)) {
        bb_free(&payload);
        return 0;
    }

    // Function section: all functions use type 0.
    bb_reset(&payload);
    bb_write_uleb(&payload, (uint32_t)func_count);
    for (size_t i = 0; i < func_count; ++i) {
        bb_write_uleb(&payload, 0);
    }
    if (!append_section(module, SECTION_FUNCTION, &payload)) {
        bb_free(&payload);
        return 0;
    }

    if (table_payload && table_payload->size > 0) {
        if (!append_section(module, SECTION_TABLE, table_payload)) {
            bb_free(&payload);
            return 0;
        }
    }

    if (memory_payload && memory_payload->size > 0) {
        if (!append_section(module, SECTION_MEMORY, memory_payload)) {
            bb_free(&payload);
            return 0;
        }
    }

    if (element_payload && element_payload->size > 0) {
        if (!append_section(module, SECTION_ELEMENT, element_payload)) {
            bb_free(&payload);
            return 0;
        }
    }

    // Code section.
    bb_reset(&payload);
    bb_write_uleb(&payload, (uint32_t)func_count);
    for (size_t i = 0; i < func_count; ++i) {
        const uint32_t body_size = (uint32_t)(body_sizes[i] + 1U);
        bb_write_uleb(&payload, body_size);
        bb_write_uleb(&payload, 0);
        bb_write_bytes(&payload, bodies[i], body_sizes[i]);
    }
    if (!append_section(module, SECTION_CODE, &payload)) {
        bb_free(&payload);
        return 0;
    }

    if (data_payload && data_payload->size > 0) {
        if (!append_section(module, SECTION_DATA, data_payload)) {
            bb_free(&payload);
            return 0;
        }
    }

    bb_free(&payload);
    return 1;
}

static int build_module_with_types(ByteBuffer* module,
                                   const uint8_t* const* bodies,
                                   const size_t* body_sizes,
                                   size_t func_count,
                                   const TypeSpec* types,
                                   size_t type_count) {
    if (!module || !bodies || !body_sizes || func_count == 0 || !types || type_count == 0) {
        return 0;
    }
    for (size_t i = 0; i < type_count; ++i) {
        if (types[i].param_count > 0 && !types[i].param_types) {
            return 0;
        }
        if (types[i].result_count > 0 && !types[i].result_types) {
            return 0;
        }
    }

    bb_reset(module);
    const uint8_t header[] = {0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00};
    if (!bb_write_bytes(module, header, sizeof(header))) {
        return 0;
    }

    ByteBuffer payload = {0};

    bb_write_uleb(&payload, (uint32_t)type_count);
    for (size_t i = 0; i < type_count; ++i) {
        bb_write_byte(&payload, 0x60);
        bb_write_uleb(&payload, types[i].param_count);
        for (uint32_t j = 0; j < types[i].param_count; ++j) {
            bb_write_byte(&payload, types[i].param_types[j]);
        }
        bb_write_uleb(&payload, types[i].result_count);
        for (uint32_t j = 0; j < types[i].result_count; ++j) {
            bb_write_byte(&payload, types[i].result_types[j]);
        }
    }
    if (!append_section(module, SECTION_TYPE, &payload)) {
        bb_free(&payload);
        return 0;
    }

    bb_reset(&payload);
    bb_write_uleb(&payload, (uint32_t)func_count);
    for (size_t i = 0; i < func_count; ++i) {
        bb_write_uleb(&payload, 0);
    }
    if (!append_section(module, SECTION_FUNCTION, &payload)) {
        bb_free(&payload);
        return 0;
    }

    bb_reset(&payload);
    bb_write_uleb(&payload, (uint32_t)func_count);
    for (size_t i = 0; i < func_count; ++i) {
        const uint32_t body_size = (uint32_t)(body_sizes[i] + 1U);
        bb_write_uleb(&payload, body_size);
        bb_write_uleb(&payload, 0);
        bb_write_bytes(&payload, bodies[i], body_sizes[i]);
    }
    if (!append_section(module, SECTION_CODE, &payload)) {
        bb_free(&payload);
        return 0;
    }

    bb_free(&payload);
    return 1;
}

static WasmModule* load_module_from_bytes(const uint8_t* bytes, size_t size) {
    WasmModule* module = wasm_module_init_from_memory(bytes, size);
    if (!module) {
        return NULL;
    }
    if (wasm_load_header(module) != 0) {
        wasm_module_free(module);
        return NULL;
    }
    if (wasm_scan_sections(module) != 0) {
        wasm_module_free(module);
        return NULL;
    }
    if (wasm_load_types(module) != 0) {
        wasm_module_free(module);
        return NULL;
    }
    if (wasm_load_functions(module) != 0) {
        wasm_module_free(module);
        return NULL;
    }
    if (wasm_load_tables(module) != 0) {
        wasm_module_free(module);
        return NULL;
    }
    if (wasm_load_memories(module) != 0) {
        wasm_module_free(module);
        return NULL;
    }
    if (wasm_load_globals(module) != 0) {
        wasm_module_free(module);
        return NULL;
    }
    if (wasm_load_elements(module) != 0) {
        wasm_module_free(module);
        return NULL;
    }
    if (wasm_load_data(module) != 0) {
        wasm_module_free(module);
        return NULL;
    }
    return module;
}

static WasmModule* load_module_from_path(const char* path, int load_exports) {
    if (!path) {
        return NULL;
    }
    WasmModule* module = wasm_module_init(path);
    if (!module) {
        return NULL;
    }
    if (wasm_load_header(module) != 0 ||
        wasm_scan_sections(module) != 0 ||
        wasm_load_types(module) != 0 ||
        wasm_load_functions(module) != 0 ||
        (load_exports && wasm_load_exports(module) != 0) ||
        wasm_load_tables(module) != 0 ||
        wasm_load_memories(module) != 0 ||
        wasm_load_globals(module) != 0 ||
        wasm_load_elements(module) != 0 ||
        wasm_load_data(module) != 0) {
        wasm_module_free(module);
        return NULL;
    }
    return module;
}

static int file_exists(const char* path) {
    if (!path) {
        return 0;
    }
    FILE* file = fopen(path, "rb");
    if (!file) {
        return 0;
    }
    fclose(file);
    return 1;
}

static int resolve_wasm_sample_path(const char* sample_name, char* out, size_t out_size) {
    if (!sample_name || !out || out_size == 0) {
        return 0;
    }
    const char* prefixes[] = {
        "wasm_samples/build",
        "../wasm_samples/build"
    };
    for (size_t i = 0; i < sizeof(prefixes) / sizeof(prefixes[0]); ++i) {
        int written = snprintf(out, out_size, "%s/%s", prefixes[i], sample_name);
        if (written <= 0 || (size_t)written >= out_size) {
            continue;
        }
        if (file_exists(out)) {
            return 1;
        }
    }
    return 0;
}

static int module_find_exported_function(const WasmModule* module,
                                         const char* const* candidate_names,
                                         size_t candidate_count,
                                         uint32_t* out_function_index) {
    if (!module || !candidate_names || candidate_count == 0 || !out_function_index) {
        return 0;
    }
    if (!module->exports || module->num_exports == 0) {
        return 0;
    }
    for (uint32_t i = 0; i < module->num_exports; ++i) {
        const WasmExport* export_desc = &module->exports[i];
        if (!export_desc->name || export_desc->kind != 0) {
            continue;
        }
        for (size_t j = 0; j < candidate_count; ++j) {
            const char* candidate = candidate_names[j];
            if (!candidate) {
                continue;
            }
            if (strcmp(export_desc->name, candidate) == 0) {
                *out_function_index = export_desc->index;
                return 1;
            }
        }
    }
    return 0;
}

static int execute_expect_i32(fa_Runtime* runtime, fa_Job* job, uint32_t function_index, i32 expected) {
    if (!runtime || !job) {
        return 0;
    }
    int status = fa_Runtime_executeJob(runtime, job, function_index);
    if (status != FA_RUNTIME_OK) {
        return 0;
    }
    const fa_JobValue* value = fa_JobStack_peek(&job->stack, 0);
    if (!value || value->kind != fa_job_value_i32 || value->payload.i32_value != expected) {
        return 0;
    }
    return 1;
}

static int run_job(ByteBuffer* module_bytes, fa_Runtime** runtime_out, fa_Job** job_out, WasmModule** module_out) {
    WasmModule* module = load_module_from_bytes(module_bytes->data, module_bytes->size);
    if (!module) {
        return 0;
    }
    fa_Runtime* runtime = fa_Runtime_init();
    if (!runtime) {
        wasm_module_free(module);
        return 0;
    }
    if (fa_Runtime_attachModule(runtime, module) != FA_RUNTIME_OK) {
        fa_Runtime_free(runtime);
        wasm_module_free(module);
        return 0;
    }
    fa_Job* job = fa_Runtime_createJob(runtime);
    if (!job) {
        fa_Runtime_free(runtime);
        wasm_module_free(module);
        return 0;
    }
    *runtime_out = runtime;
    *job_out = job;
    *module_out = module;
    return 1;
}

static void cleanup_job(fa_Runtime* runtime, fa_Job* job, WasmModule* module, ByteBuffer* module_bytes, ByteBuffer* instructions) {
    if (runtime && job) {
        (void)fa_Runtime_destroyJob(runtime, job);
    }
    if (runtime) {
        fa_Runtime_free(runtime);
    }
    if (module) {
        wasm_module_free(module);
    }
    if (module_bytes) {
        bb_free(module_bytes);
    }
    if (instructions) {
        bb_free(instructions);
    }
}

static fa_JobValue test_i32_stack_value(i32 value) {
    fa_JobValue result;
    memset(&result, 0, sizeof(result));
    result.kind = fa_job_value_i32;
    result.is_signed = true;
    result.bit_width = 32U;
    result.payload.i32_value = value;
    return result;
}

/*
 * The hot path must remain allocation-free no matter how many operations are
 * performed, provided live operand depth stays inside the forwarding window.
 * Deeper stacks spill contiguously and retain that capacity for job reuse.
 */
static int test_job_register_forwarding_window(void) {
    fa_JobStack stack;
    memset(&stack, 0, sizeof(stack));

    for (uint32_t i = 0; i < 200000U; ++i) {
        const fa_JobValue lhs = test_i32_stack_value((i32)i);
        const fa_JobValue rhs = test_i32_stack_value((i32)(i + 1U));
        fa_JobValue popped;
        if (!fa_JobStack_push(&stack, &lhs) || !fa_JobStack_push(&stack, &rhs) ||
            !fa_JobStack_pop(&stack, &popped) || popped.payload.i32_value != rhs.payload.i32_value ||
            !fa_JobStack_pop(&stack, &popped) || popped.payload.i32_value != lhs.payload.i32_value) {
            fa_JobStack_free(&stack);
            return 1;
        }
    }
    if (stack.size != 0 || stack.spill_values != NULL || stack.spill_capacity != 0) {
        fa_JobStack_free(&stack);
        return 1;
    }

    const size_t depth = (size_t)FA_JOB_REGISTER_WINDOW_SIZE + 37U;
    for (size_t i = 0; i < depth; ++i) {
        const fa_JobValue value = test_i32_stack_value((i32)i);
        if (!fa_JobStack_push(&stack, &value)) {
            fa_JobStack_free(&stack);
            return 1;
        }
    }
    if (stack.size != depth || stack.window_count != FA_JOB_REGISTER_WINDOW_SIZE ||
        stack.spill_count != depth - FA_JOB_REGISTER_WINDOW_SIZE || !stack.spill_values) {
        fa_JobStack_free(&stack);
        return 1;
    }
    for (size_t i = 0; i < depth; ++i) {
        const fa_JobValue* value = fa_JobStack_peek(&stack, i);
        if (!value || value->kind != fa_job_value_i32 ||
            value->payload.i32_value != (i32)(depth - 1U - i)) {
            fa_JobStack_free(&stack);
            return 1;
        }
    }

    fa_JobValue* retained_spill = stack.spill_values;
    const size_t retained_capacity = stack.spill_capacity;
    fa_JobStack_reset(&stack);
    for (size_t i = 0; i < depth; ++i) {
        const fa_JobValue value = test_i32_stack_value((i32)i);
        if (!fa_JobStack_push(&stack, &value)) {
            fa_JobStack_free(&stack);
            return 1;
        }
    }
    if (stack.spill_values != retained_spill || stack.spill_capacity != retained_capacity) {
        fa_JobStack_free(&stack);
        return 1;
    }
    for (size_t i = depth; i > 0; --i) {
        fa_JobValue value;
        if (!fa_JobStack_pop(&stack, &value) || value.kind != fa_job_value_i32 ||
            value.payload.i32_value != (i32)(i - 1U)) {
            fa_JobStack_free(&stack);
            return 1;
        }
    }
    if (stack.size != 0 || stack.window_count != 0 || stack.spill_count != 0) {
        fa_JobStack_free(&stack);
        return 1;
    }

    fa_JobStack_free(&stack);
    return 0;
}

static int test_job_stack_depth_limit(void) {
    fa_JobStack stack;
    memset(&stack, 0, sizeof(stack));
    const fa_JobValue value = test_i32_stack_value(7);
    const fa_JobValue overflow = test_i32_stack_value(9);

    for (size_t i = 0; i < (size_t)FA_JOB_STACK_MAX_DEPTH; ++i) {
        if (!fa_JobStack_push(&stack, &value)) {
            fa_JobStack_free(&stack);
            return 1;
        }
    }
    if (fa_JobStack_push(&stack, &overflow)) {
        fa_JobStack_free(&stack);
        return 1;
    }
    const fa_JobValue* top = fa_JobStack_peek(&stack, 0);
    if (stack.size != (size_t)FA_JOB_STACK_MAX_DEPTH || !top ||
        top->payload.i32_value != value.payload.i32_value) {
        fa_JobStack_free(&stack);
        return 1;
    }

    fa_JobStack_free(&stack);
    return 0;
}

/* Interleave overflow and refill with mixed typed values. Fixed slots must
 * keep their absolute positions; both backends must expose the same stack. */
static int test_job_register_backend_ordering(void) {
    fa_JobStack stack = {0};
    const size_t count = FA_JOB_REGISTER_WINDOW_SIZE + 19U;
    for (size_t i = 0; i < count; ++i) {
        fa_JobValue value = test_i32_stack_value((i32)i);
        if (!fa_JobStack_push(&stack, &value)) goto fail;
    }
    for (size_t i = count; i > 0; --i) {
        const fa_JobValue* top = fa_JobStack_peek(&stack, 0);
        if (!top || top->payload.i32_value != (i32)(i - 1U)) goto fail;
        fa_JobValue vector = {0};
        vector.kind = fa_job_value_v128;
        vector.bit_width = 128;
        vector.payload.v128_value.low = i;
        vector.payload.v128_value.high = ~((u64)i);
        if (!fa_JobStack_push(&stack, &vector)) goto fail;
        fa_JobValue popped;
        if (!fa_JobStack_pop(&stack, &popped) || popped.kind != fa_job_value_v128 ||
            popped.payload.v128_value.low != i || popped.payload.v128_value.high != ~((u64)i)) goto fail;
#if FA_JOB_FIXED_REGISTERS
        if (stack.window_start != 0 || stack.window[0].payload.i32_value != 0) goto fail;
#endif
        if (!fa_JobStack_pop(&stack, &popped) || popped.payload.i32_value != (i32)(i - 1U)) goto fail;
    }
    if (fa_JobStack_peek(&stack, 0) || fa_JobStack_pop(&stack, NULL)) goto fail;
    fa_JobStack_free(&stack);
    return 0;
fail:
    fa_JobStack_free(&stack);
    return 1;
}

static int test_job_immediate_window_bounds(void) {
    fa_Job* job = fa_Job_init();
    if (!job) {
        return 1;
    }
    for (uint32_t i = 0; i < FA_JOB_DATA_FLOW_WINDOW_SIZE; ++i) {
        if (!fa_JobRegWindow_push(job, &i, sizeof(i))) {
            fa_JobStack_free(&job->stack);
            free(job);
            return 1;
        }
    }
    const uint32_t overflow = UINT32_MAX;
    if (fa_JobRegWindow_push(job, &overflow, sizeof(overflow)) ||
        job->reg_count != FA_JOB_DATA_FLOW_WINDOW_SIZE) {
        fa_JobStack_free(&job->stack);
        free(job);
        return 1;
    }
    for (uint32_t i = FA_JOB_DATA_FLOW_WINDOW_SIZE; i > 0; --i) {
        uint32_t value = UINT32_MAX;
        if (!fa_JobRegWindow_pop(job, &value, sizeof(value)) || value != i - 1U) {
            fa_JobStack_free(&job->stack);
            free(job);
            return 1;
        }
    }
    if (job->reg_count != 0 || job->reg != NULL ||
        fa_JobRegWindow_pop(job, &((uint32_t){0}), sizeof(uint32_t))) {
        fa_JobStack_free(&job->stack);
        free(job);
        return 1;
    }

    fa_JobStack_free(&job->stack);
    free(job);
    return 0;
}

static int test_stack_arithmetic(void) {
    ByteBuffer instructions = {0};
    if (!bb_write_byte(&instructions, 0x41) || !bb_write_sleb32(&instructions, 7)) {
        bb_free(&instructions);
        return 1;
    }
    if (!bb_write_byte(&instructions, 0x41) || !bb_write_sleb32(&instructions, 5)) {
        bb_free(&instructions);
        return 1;
    }
    if (!bb_write_byte(&instructions, 0x6A) || !bb_write_byte(&instructions, 0x0B)) {
        bb_free(&instructions);
        return 1;
    }

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module(&module_bytes, bodies, sizes, 1, 0, 0, 0, 0, kResultI32, 1, NULL, 0)) {
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    if (status != FA_RUNTIME_OK) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    const fa_JobValue* value = fa_JobStack_peek(&job->stack, 0);
    if (!value || value->kind != fa_job_value_i32 || value->payload.i32_value != 12) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return 0;
}

static int test_jit_cache_dispatch(void) {
    test_set_env("FAYASM_MICROCODE", "1");
    test_set_env("FAYASM_JIT_PRESCAN", "1");

    ByteBuffer instructions = {0};
    if (!bb_write_byte(&instructions, 0x41) || !bb_write_sleb32(&instructions, 7)) {
        bb_free(&instructions);
        return 1;
    }
    if (!bb_write_byte(&instructions, 0x41) || !bb_write_sleb32(&instructions, 5)) {
        bb_free(&instructions);
        return 1;
    }
    if (!bb_write_byte(&instructions, 0x6A) || !bb_write_byte(&instructions, 0x0B)) {
        bb_free(&instructions);
        return 1;
    }

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module(&module_bytes, bodies, sizes, 1, 0, 0, 0, 0, kResultI32, 1, NULL, 0)) {
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }

    WasmModule* module = load_module_from_bytes(module_bytes.data, module_bytes.size);
    if (!module) {
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }

    fa_Runtime* runtime = fa_Runtime_init();
    if (!runtime) {
        wasm_module_free(module);
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }
    runtime->jit_context.config.min_ram_bytes = 0;
    runtime->jit_context.config.min_cpu_count = 1;
    runtime->jit_context.config.min_hot_loop_hits = 0;
    runtime->jit_context.config.min_executed_ops = 1;
    runtime->jit_context.config.min_advantage_score = 0.0f;
    runtime->jit_context.config.prescan_functions = true;

    if (fa_Runtime_attachModule(runtime, module) != FA_RUNTIME_OK) {
        fa_Runtime_free(runtime);
        wasm_module_free(module);
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }

    fa_Job* job = fa_Runtime_createJob(runtime);
    if (!job) {
        cleanup_job(runtime, NULL, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    if (status != FA_RUNTIME_OK) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    const fa_JobValue* value = fa_JobStack_peek(&job->stack, 0);
    if (!value || value->kind != fa_job_value_i32 || value->payload.i32_value != 12) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    if (!fa_ops_microcode_enabled() || runtime->jit_prepared_executions == 0) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    /* Constants bind on first execution, then reuse exact bytes without a
     * second decode. The count must reset rather than accumulate. */
    for (int repeat = 0; repeat < 2; ++repeat) {
        if (!execute_expect_i32(runtime, job, 0, 12) ||
            runtime->jit_bytecode_executions != 2 || runtime->jit_program_prepare_calls != 0) {
            cleanup_job(runtime, job, module, &module_bytes, &instructions);
            return 1;
        }
    }

    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return 0;
}

/* Regression: function bodies with more recorded opcodes than the JIT budget
 * cap (max_ops_per_chunk) must not re-prepare their microcode program on
 * every executed instruction. Builds a body with >1200 opcodes (beyond the
 * default 512 cap), runs it twice, and asserts the second execution performs
 * zero program (re)builds (jit_program_prepare_calls resets per execution). */
static int test_jit_large_body_prepare_once(void) {
    test_set_env("FAYASM_MICROCODE", "1");
    /* Prescan would prepare the function at attach time and hide the
     * first-execution prepare this test asserts on. */
    test_set_env("FAYASM_JIT_PRESCAN", "0");
    test_set_env("FAYASM_JIT_PRESCAN_FORCE", "0");

    ByteBuffer instructions = {0};
    for (int i = 0; i < 600; ++i) {
        if (!bb_write_byte(&instructions, 0x41) || !bb_write_sleb32(&instructions, 1) ||
            !bb_write_byte(&instructions, 0x1A)) { /* i32.const 1; drop */
            bb_free(&instructions);
            return 1;
        }
    }
    if (!bb_write_byte(&instructions, 0x41) || !bb_write_sleb32(&instructions, 42) ||
        !bb_write_byte(&instructions, 0x0B)) {
        bb_free(&instructions);
        return 1;
    }

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module(&module_bytes, bodies, sizes, 1, 0, 0, 0, 0, kResultI32, 1, NULL, 0)) {
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }

    WasmModule* module = load_module_from_bytes(module_bytes.data, module_bytes.size);
    if (!module) {
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }
    fa_Runtime* runtime = fa_Runtime_init();
    if (!runtime) {
        wasm_module_free(module);
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }
    /* Even the minimum 64 KiB resident budget must fit a capped chunk. */
    runtime->jit_context.config.max_cache_percent = 0;
    runtime->jit_context.config.min_ram_bytes = 0;
    runtime->jit_context.config.min_cpu_count = 1;
    runtime->jit_context.config.min_hot_loop_hits = 0;
    runtime->jit_context.config.min_executed_ops = 1;
    runtime->jit_context.config.min_advantage_score = 0.0f;

    if (fa_Runtime_attachModule(runtime, module) != FA_RUNTIME_OK) {
        fa_Runtime_free(runtime);
        wasm_module_free(module);
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }
    fa_Job* job = fa_Runtime_createJob(runtime);
    if (!job) {
        cleanup_job(runtime, NULL, module, &module_bytes, &instructions);
        return 1;
    }

    /* First execution records opcodes and prepares (up to the budget cap). */
    int status = fa_Runtime_executeJob(runtime, job, 0);
    if (status != FA_RUNTIME_OK || !fa_ops_microcode_enabled() ||
        runtime->jit_program_prepare_calls == 0) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    /* Second execution: everything preparable is prepared; any rebuild here
     * means the capped-body staleness check regressed. */
    status = fa_Runtime_executeJob(runtime, job, 0);
    int ok = (status == FA_RUNTIME_OK);
    if (ok) {
        const fa_JobValue* value = fa_JobStack_peek(&job->stack, 0);
        ok = (value && value->kind == fa_job_value_i32 && value->payload.i32_value == 42);
    }
    if (ok && runtime->jit_program_prepare_calls != 0) {
        ok = 0;
    }
    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return ok ? 0 : 1;
}

static int test_jit_bound_scalar_immediates(void) {
    test_set_env("FAYASM_MICROCODE", "1");
    const uint8_t types[] = {VALTYPE_I32, VALTYPE_I64, VALTYPE_F32, VALTYPE_F64};
    const uint8_t adds[] = {0x6A, 0x7C, 0x92, 0xA0};
    for (size_t type = 0; type < 4; ++type) {
        ByteBuffer code = {0}, bytes = {0};
        bb_write_byte(&code, 0x20); bb_write_uleb(&code, 0); /* get argument */
        bb_write_byte(&code, (uint8_t)(0x41 + type));
        if (type < 2) bb_write_sleb32(&code, -12345);
        else if (type == 2) bb_write_f32(&code, -0.5f);
        else bb_write_f64(&code, -0.5);
        bb_write_byte(&code, adds[type]);
        bb_write_byte(&code, 0x22); bb_write_uleb(&code, 0); /* tee */
        bb_write_byte(&code, 0x21); bb_write_uleb(&code, 0); /* set */
        bb_write_byte(&code, 0x20); bb_write_uleb(&code, 0); /* get */
        bb_write_byte(&code, 0x0B);
        const uint8_t* bodies[] = {code.data};
        const size_t sizes[] = {code.size};
        if (!build_module(&bytes, bodies, sizes, 1, 0, 0, 0, 0, &types[type], 1, &types[type], 1)) {
            bb_free(&code); bb_free(&bytes); return 1;
        }
        fa_Runtime* runtime = NULL; fa_Job* job = NULL; WasmModule* module = NULL;
        if (!run_job(&bytes, &runtime, &job, &module)) {
            bb_free(&code); bb_free(&bytes); return 1;
        }
        runtime->jit_context.config.min_ram_bytes = 0;
        runtime->jit_context.config.min_cpu_count = 1;
        runtime->jit_context.config.min_hot_loop_hits = 0;
        runtime->jit_context.config.min_executed_ops = 0;
        runtime->jit_context.config.min_advantage_score = 0;
        int failed = 0;
        for (int repeat = 0; repeat < 4; ++repeat) {
            fa_JobValue arg = {0};
            arg.kind = (fa_JobValueKind)(fa_job_value_i32 + type);
            arg.bit_width = (type == 0 || type == 2) ? 32 : 64;
            arg.is_signed = type < 2;
            if (type == 0) arg.payload.i32_value = 12350 + repeat;
            if (type == 1) arg.payload.i64_value = 12350 + repeat;
            if (type == 2) arg.payload.f32_value = 5.5f + repeat;
            if (type == 3) arg.payload.f64_value = 5.5 + repeat;
            const int status = fa_Runtime_executeJobWithArgs(runtime, job, 0, &arg, 1);
            const fa_JobValue* value = fa_JobStack_peek(&job->stack, 0);
            if (status != FA_RUNTIME_OK || !value || value->kind != arg.kind ||
                (type == 0 && value->payload.i32_value != 5 + repeat) ||
                (type == 1 && value->payload.i64_value != 5 + repeat) ||
                (type == 2 && value->payload.f32_value != 5.0f + repeat) ||
                (type == 3 && value->payload.f64_value != 5.0 + repeat) ||
                /* Lazy preparation may rebuild during the first traversal;
                 * the second binds the final program, the third reuses it. */
                (repeat > 1 && runtime->jit_bytecode_executions != 5)) { failed = 1; break; }
        }
        cleanup_job(runtime, job, module, &bytes, &code);
        if (failed) return 1;
    }
    return 0;
}

static int test_microcode_float_select(void) {
    test_set_env("FAYASM_MICROCODE", "1");
    if (!fa_ops_microcode_enabled()) {
        return 1;
    }
    const Operation* steps = NULL;
    uint8_t count = 0;
    if (!fa_ops_get_microcode_steps(0x8B, &steps, &count) || !steps || count == 0) {
        return 1;
    }
    if (!fa_ops_get_microcode_steps(0x96, &steps, &count) || !steps || count == 0) {
        return 1;
    }
    if (!fa_ops_get_microcode_steps(0xBC, &steps, &count) || !steps || count == 0) {
        return 1;
    }
    if (!fa_ops_get_microcode_steps(0x1B, &steps, &count) || !steps || count == 0) {
        return 1;
    }
    return 0;
}

/* Compare typed register microcode with descriptor execution at each side
 * of the spill boundary. Includes modulo overflow, masked shift counts,
 * signed zero, and infinities, plus underflow/type failure stack retention. */
static int test_microcode_register_binary(void) {
    const uint8_t opcodes[] = {0x6A,0x6B,0x6C,0x71,0x72,0x73,0x74,0x76,
        0x7C,0x7D,0x7E,0x83,0x84,0x85,0x86,0x88,
        0x92,0x93,0x94,0x95,0xA0,0xA1,0xA2,0xA3};
    test_set_env("FAYASM_MICROCODE", "1");
    fa_Job* fast = fa_Job_init();
    fa_Job* reference = fa_Job_init();
    if (!fast || !reference) { free(fast); free(reference); return 1; }
    int failed = 0;
    for (size_t o = 0; o < sizeof(opcodes) && !failed; ++o) {
        const fa_WasmOp* descriptor = fa_get_op(opcodes[o]);
        fa_JitPreparedOp prepared;
        if (!descriptor || !fa_jit_prepare_op(descriptor, &prepared) ||
            prepared.steps[0] == descriptor->operation) { failed = 1; break; }
        for (size_t depth = 0; depth < FA_JOB_REGISTER_WINDOW_SIZE + 3U && !failed; ++depth) {
            for (int edge = 0; edge < 4 && !failed; ++edge) {
                fa_JobStack_reset(&fast->stack);
                fa_JobStack_reset(&reference->stack);
                fa_JobValue sentinel = test_i32_stack_value(123);
                for (size_t i = 0; i < depth; ++i) {
                    if (!fa_JobStack_push(&fast->stack, &sentinel) ||
                        !fa_JobStack_push(&reference->stack, &sentinel)) failed = 1;
                }
                fa_JobValue lhs = {0}, rhs = {0};
                lhs.bit_width = rhs.bit_width = descriptor->type.size * 8U;
                lhs.is_signed = rhs.is_signed = true;
                if (descriptor->type.type == wt_float) {
                    lhs.kind = rhs.kind = descriptor->type.size == 8 ? fa_job_value_f64 : fa_job_value_f32;
                    const double a[] = {1.5, -0.0, 1.0, -3.25};
                    const double b[] = {2.0, 2.0, 0.0, 1.25};
                    if (descriptor->type.size == 8) {
                        lhs.payload.f64_value = a[edge]; rhs.payload.f64_value = b[edge];
                    } else {
                        lhs.payload.f32_value = (float)a[edge]; rhs.payload.f32_value = (float)b[edge];
                    }
                } else if (descriptor->type.size == 8) {
                    lhs.kind = rhs.kind = fa_job_value_i64;
                    const u64 a[] = {UINT64_MAX, INT64_MAX, 0, 0x8000000000000000ULL};
                    const u64 b[] = {2, 1, 1, 65};
                    lhs.payload.u64_value = a[edge]; rhs.payload.u64_value = b[edge];
                } else {
                    lhs.kind = rhs.kind = fa_job_value_i32;
                    const u32 a[] = {UINT32_MAX, INT32_MAX, 0, 0x80000000U};
                    const u32 b[] = {2, 1, 1, 33};
                    lhs.payload.u32_value = a[edge]; rhs.payload.u32_value = b[edge];
                }
                if (!fa_JobStack_push(&fast->stack, &lhs) || !fa_JobStack_push(&fast->stack, &rhs) ||
                    !fa_JobStack_push(&reference->stack, &lhs) || !fa_JobStack_push(&reference->stack, &rhs) ||
                    fa_jit_execute_prepared_op(&prepared, NULL, fast) != FA_RUNTIME_OK ||
                    descriptor->operation(NULL, reference, descriptor) != FA_RUNTIME_OK ||
                    fast->stack.size != depth + 1U) { failed = 1; break; }
                for (size_t i = 0; i <= depth; ++i) {
                    const fa_JobValue* a = fa_JobStack_peek(&fast->stack, i);
                    const fa_JobValue* b = fa_JobStack_peek(&reference->stack, i);
                    if (!a || !b || a->kind != b->kind || a->is_signed != b->is_signed ||
                        a->bit_width != b->bit_width || memcmp(&a->payload, &b->payload, sizeof(a->payload))) failed = 1;
                }
                const fa_JobValue* result = fa_JobStack_peek(&fast->stack, 0);
                if (result && edge == 1 &&
                    ((opcodes[o] == 0x6A && result->payload.u32_value != 0x80000000U) ||
                     (opcodes[o] == 0x7C && result->payload.u64_value != 0x8000000000000000ULL))) failed = 1;
            }
        }
        fa_JobStack_reset(&fast->stack);
        fa_JobValue value = {0}; value.kind = fa_job_value_v128;
        if (!fa_JobStack_push(&fast->stack, &value) ||
            fa_jit_execute_prepared_op(&prepared, NULL, fast) != FA_RUNTIME_ERR_TRAP || fast->stack.size != 1 ||
            !fa_JobStack_push(&fast->stack, &value) ||
            fa_jit_execute_prepared_op(&prepared, NULL, fast) != FA_RUNTIME_ERR_TRAP || fast->stack.size != 2) failed = 1;
    }
    fa_JobStack_free(&fast->stack); fa_JobStack_free(&reference->stack);
    free(fast); free(reference);
    return failed;
}

/* Every scalar opcode must agree with descriptor execution, including stack
 * contents on failure. Exercise the serial path directly rather than relying
 * on a hot-loop heuristic to happen to compile a fixture. */
static fa_JobValue sequence_test_value(uint8_t code, unsigned edge, unsigned rhs) {
    fa_JobValue v = {0};
    if (code <= 0x4F || (code >= 0x67 && code <= 0x78) || code == 0xAC || code == 0xAD ||
        code == 0xB2 || code == 0xB3 || code == 0xB7 || code == 0xB8 || code == 0xBE || code == 0xC0 || code == 0xC1)
        v.kind = fa_job_value_i32;
    else if (code <= 0x5A || (code >= 0x79 && code <= 0x8A) || code == 0xA7 || code == 0xB4 || code == 0xB5 ||
             code == 0xB9 || code == 0xBA || code == 0xBF || code >= 0xC2) v.kind = fa_job_value_i64;
    else if (code <= 0x60 || (code >= 0x8B && code <= 0x98) || code == 0xA8 || code == 0xA9 ||
             code == 0xAE || code == 0xAF || code == 0xBB || code == 0xBC) v.kind = fa_job_value_f32;
    else v.kind = fa_job_value_f64;
    v.bit_width = (v.kind == fa_job_value_i32 || v.kind == fa_job_value_f32) ? 32 : 64;
    v.is_signed = v.kind <= fa_job_value_i64 && edge != 4;
    const i64 integers[] = {17, -7, 0, INT64_MIN, -1};
    const double floats[] = {17.25, -7.5, -0.0, INFINITY, NAN};
    if (v.kind == fa_job_value_i32) v.payload.i32_value = rhs ? (edge == 3 ? -1 : edge == 2 ? 0 : 3) : edge == 3 ? INT32_MIN : (i32)integers[edge];
    if (v.kind == fa_job_value_i64) v.payload.i64_value = rhs ? (edge == 3 ? -1 : edge == 2 ? 0 : 3) : integers[edge];
    if (v.kind == fa_job_value_f32) v.payload.f32_value = rhs ? 3.0f : (float)floats[edge];
    if (v.kind == fa_job_value_f64) v.payload.f64_value = rhs ? 3.0 : floats[edge];
    return v;
}

static int test_jit_sequence_scalar_parity(void) {
    fa_Runtime* runtime = fa_Runtime_init();
    fa_Job* serial = fa_Job_init(); fa_Job* reference = fa_Job_init();
    if (!runtime || !serial || !reference) { fa_Runtime_free(runtime); free(serial); free(reference); return 1; }
    int failed = 0;
    for (unsigned code = 0x45; code <= 0xC4 && !failed; ++code) {
        const fa_WasmOp* desc = fa_get_op((uint8_t)code);
        fa_JitPreparedOp prepared;
        if (!desc || !fa_jit_prepare_op(desc, &prepared)) { failed = 1; break; }
        prepared.source_pc = 1; prepared.next_pc = 2;
        fa_JitProgram program = {&prepared, 1, 1};
        const int32_t map[] = {-1, 0, -1};
        for (unsigned edge = 0; edge < 7 && !failed; ++edge) {
            fa_JobStack_reset(&serial->stack); fa_JobStack_reset(&reference->stack);
            const size_t base = edge % 2 ? FA_JOB_REGISTER_WINDOW_SIZE + 3U : 0;
            const fa_JobValue sentinel = test_i32_stack_value(999);
            for (size_t n = 0; n < base; ++n) {
                if (!fa_JobStack_push(&serial->stack, &sentinel) || !fa_JobStack_push(&reference->stack, &sentinel)) failed = 1;
            }
            const unsigned arity = edge == 6 ? 0 : desc->num_pull;
            for (unsigned n = 0; n < arity; ++n) {
                fa_JobValue v = sequence_test_value((uint8_t)code, edge < 5 ? edge : 0, n);
                if (edge == 5) v.kind = fa_job_value_v128;
                if (!fa_JobStack_push(&serial->stack, &v) || !fa_JobStack_push(&reference->stack, &v)) failed = 1;
            }
            size_t executed = 0, immediates = 0; uint32_t pc = 1;
            int a = fa_jit_execute_sequence(&program, map, 3, &pc, 64, runtime, serial, &executed, &immediates);
            int b = desc->operation(runtime, reference, desc);
            if (a != b || serial->stack.size != reference->stack.size || executed != 1 || pc != 2) failed = 1;
            for (size_t n = 0; n < serial->stack.size && !failed; ++n) {
                const fa_JobValue* x = fa_JobStack_peek(&serial->stack, n);
                const fa_JobValue* y = fa_JobStack_peek(&reference->stack, n);
                if (x->kind != y->kind || x->is_signed != y->is_signed || x->bit_width != y->bit_width ||
                    memcmp(&x->payload, &y->payload, sizeof(x->payload))) failed = 1;
            }
            if (failed) fprintf(stderr, "sequence parity failed opcode=%02x edge=%u status=%d/%d\n", code, edge, a, b);
        }
    }
    fa_JobStack_free(&serial->stack); fa_JobStack_free(&reference->stack);
    free(serial); free(reference); fa_Runtime_free(runtime);
    return failed;
}

static int test_jit_sequence_chain(void) {
    test_set_env("FAYASM_MICROCODE", "1");
    ByteBuffer code = {0}, bytes = {0};
    for (int i = 1; i <= 128; ++i) { bb_write_byte(&code, 0x41); bb_write_sleb32(&code, i); }
    for (int i = 1; i < 128; ++i) bb_write_byte(&code, 0x6A);
    bb_write_byte(&code, 0x0B);
    const uint8_t* bodies[] = {code.data}; const size_t sizes[] = {code.size};
    if (!build_module(&bytes, bodies, sizes, 1, 0, 0, 0, 0, kResultI32, 1, NULL, 0)) {
        bb_free(&bytes); bb_free(&code); return 1;
    }
    fa_Runtime* runtime = NULL; fa_Job* job = NULL; WasmModule* module = NULL;
    if (!run_job(&bytes, &runtime, &job, &module)) { bb_free(&bytes); bb_free(&code); return 1; }
    runtime->jit_context.config.min_ram_bytes = 0;
    runtime->jit_context.config.min_cpu_count = 1;
    runtime->jit_context.config.min_executed_ops = 0;
    runtime->jit_context.config.min_hot_loop_hits = 0;
    runtime->jit_context.config.min_advantage_score = 0;
    runtime->jit_context.config.execute_sequences = true;
    int failed = 0;
    for (int i = 0; i < 4; ++i) {
        if (!execute_expect_i32(runtime, job, 0, 8256) ||
            (i > 1 && (runtime->jit_sequence_ops != 256 || runtime->jit_sequence_executions != 1 ||
                       runtime->jit_stats.executed_ops != 256))) { failed = 1; break; }
    }
    cleanup_job(runtime, job, module, &bytes, &code);
    return failed;
}

static int test_jit_sequence_memory_parity(void) {
    int failed = 0;
    for (uint8_t code = 0x28; code <= 0x3E && !failed; ++code) {
        for (unsigned edge = 0; edge < 4 && !failed; ++edge) {
            fa_Runtime* a = fa_Runtime_init(); fa_Runtime* b = fa_Runtime_init();
            fa_Job* x = fa_Job_init(); fa_Job* y = fa_Job_init();
            if (!a || !b || !x || !y) { fa_Runtime_free(a); fa_Runtime_free(b); free(x); free(y); return 1; }
            uint8_t data_a[64], data_b[64];
            for (size_t n = 0; n < sizeof(data_a); ++n) data_a[n] = data_b[n] = (uint8_t)(n * 13 + 1);
            a->memories = calloc(2, sizeof(*a->memories)); b->memories = calloc(2, sizeof(*b->memories));
            if (!a->memories || !b->memories) { fa_Runtime_free(a); fa_Runtime_free(b); free(x); free(y); return 1; }
            a->memories_count = b->memories_count = 2;
            a->memories[1].data = data_a; b->memories[1].data = data_b;
            a->memories[1].size_bytes = b->memories[1].size_bytes = 64;
            a->memories[1].is_memory64 = b->memories[1].is_memory64 = true;
            fa_JitPreparedOp prepared;
            const fa_WasmOp* desc = fa_get_op(code);
            if (!fa_jit_prepare_op(desc, &prepared)) failed = 1;
            prepared.source_pc = 1; prepared.next_pc = 2;
            prepared.arg_count = 3;
            prepared.arg_sizes[0] = prepared.arg_sizes[1] = 4; prepared.arg_sizes[2] = 8;
            const uint32_t mem_index = 1, align = 0; const u64 offset = 3;
            memcpy(prepared.immediate, &mem_index, 4); memcpy(prepared.immediate + 4, &align, 4);
            memcpy(prepared.immediate + 8, &offset, 8);
            /* Binding metadata is the same information already decoded above. */
            prepared.memory_index = mem_index; prepared.memory_offset = offset;
            fa_JobValue addr = {0}; addr.kind = edge == 3 ? fa_job_value_i32 : fa_job_value_i64;
            addr.bit_width = edge == 3 ? 32 : 64;
            addr.payload.u64_value = edge == 0 ? 0 : edge == 1 ? 60 : UINT64_MAX;
            fa_JobStack_push(&x->stack, &addr); fa_JobStack_push(&y->stack, &addr);
            if (code >= 0x36) {
                fa_JobValue value = {0}; value.bit_width = desc->type.size * 8U;
                if (desc->type.type == wt_float) {
                    value.kind = desc->type.size == 8 ? fa_job_value_f64 : fa_job_value_f32;
                    if (value.kind == fa_job_value_f64) value.payload.f64_value = -17.5;
                    else value.payload.f32_value = -17.5f;
                } else {
                    value.kind = desc->type.size == 8 ? fa_job_value_i64 : fa_job_value_i32;
                    value.payload.u64_value = UINT64_MAX;
                }
                fa_JobStack_push(&x->stack, &value); fa_JobStack_push(&y->stack, &value);
            }
            fa_JobRegWindow_push(y, &mem_index, 4); fa_JobRegWindow_push(y, &align, 4); fa_JobRegWindow_push(y, &offset, 8);
            fa_JitProgram program = {&prepared, 1, 1}; const int32_t map[] = {-1,0,-1};
            size_t executed = 0, immediates = 0; uint32_t pc = 1;
            int status_a = fa_jit_execute_sequence(&program, map, 3, &pc, 64, a, x, &executed, &immediates);
            int status_b = desc->operation(b, y, desc);
            if (status_a != status_b || x->stack.size != y->stack.size || memcmp(data_a, data_b, 64)) failed = 1;
            for (size_t n = 0; n < x->stack.size && !failed; ++n) {
                const fa_JobValue* v = fa_JobStack_peek(&x->stack, n);
                const fa_JobValue* w = fa_JobStack_peek(&y->stack, n);
                if (v->kind != w->kind || v->is_signed != w->is_signed || v->bit_width != w->bit_width ||
                    memcmp(&v->payload, &w->payload, sizeof(v->payload))) failed = 1;
            }
            if (failed) fprintf(stderr, "sequence memory parity failed opcode=%02x edge=%u\n", code, edge);
            fa_JobStack_free(&x->stack); fa_JobStack_free(&y->stack); free(x); free(y);
            fa_Runtime_free(a); fa_Runtime_free(b);
        }
    }
    return failed;
}

static int sequence_evict_on_memory_load(fa_Runtime* runtime, uint32_t index,
                                        fa_RuntimeMemory* memory, void* user_data) {
    (void)runtime; (void)index;
    fa_jit_program_free((fa_JitProgram*)user_data);
    static uint8_t data[8] = {42};
    memory->data = data;
    return FA_RUNTIME_OK;
}

static int test_jit_sequence_callback_eviction(void) {
    fa_Runtime* runtime = fa_Runtime_init(); fa_Job* job = fa_Job_init();
    if (!runtime || !job) { fa_Runtime_free(runtime); free(job); return 1; }
    runtime->memories = calloc(1, sizeof(*runtime->memories)); runtime->memories_count = 1;
    if (!runtime->memories) { fa_Runtime_free(runtime); free(job); return 1; }
    runtime->memories[0].size_bytes = 8; runtime->memories[0].is_spilled = true;
    const uint8_t code = 0x28; fa_JitProgram program = {0};
    if (!fa_jit_prepare_program_from_opcodes(&code, 1, &program)) { fa_Runtime_free(runtime); free(job); return 1; }
    program.ops[0].source_pc = 1; program.ops[0].next_pc = 2;
    program.ops[0].arg_count = 2; program.ops[0].arg_sizes[0] = program.ops[0].arg_sizes[1] = 4;
    fa_RuntimeSpillHooks hooks = {0}; hooks.memory_load = sequence_evict_on_memory_load; hooks.user_data = &program;
    fa_Runtime_setSpillHooks(runtime, &hooks);
    fa_JobValue addr = test_i32_stack_value(0); fa_JobStack_push(&job->stack, &addr);
    const int32_t map[] = {-1,0,-1}; uint32_t pc = 1; size_t executed = 0, immediates = 0;
    int status = fa_jit_execute_sequence(&program, map, 3, &pc, 64, runtime, job, &executed, &immediates);
    const fa_JobValue* value = fa_JobStack_peek(&job->stack, 0);
    int failed = status != FA_RUNTIME_OK || program.ops != NULL || !value || value->payload.i32_value != 42 || executed != 1;
    fa_jit_program_free(&program); fa_JobStack_free(&job->stack); free(job); fa_Runtime_free(runtime);
    return failed;
}

static int test_jit_sequence_depth_cap(void) {
    fa_Runtime* runtime = fa_Runtime_init(); fa_Job* job = fa_Job_init();
    if (!runtime || !job) { fa_Runtime_free(runtime); free(job); return 1; }
    fa_JobValue v = test_i32_stack_value(7);
    for (size_t n = 0; n < FA_JOB_STACK_MAX_DEPTH; ++n) {
        if (!fa_JobStack_push(&job->stack, &v)) { fa_JobStack_free(&job->stack); free(job); fa_Runtime_free(runtime); return 1; }
    }
    fa_JobStack_pop(&job->stack, NULL);
    fa_JitPreparedOp ops[2];
    int failed = !fa_jit_prepare_op(fa_get_op(0x41), &ops[0]);
    ops[0].source_pc = 1; ops[0].next_pc = 2; ops[0].arg_count = 1;
    ops[0].arg_sizes[0] = ops[0].immediate_size = 4;
    const i32 one = 1; memcpy(ops[0].immediate, &one, sizeof(one));
    ops[1] = ops[0]; ops[1].source_pc = 2; ops[1].next_pc = 3;
    fa_JitProgram program = {ops,2,2}; const int32_t map[] = {-1,0,1,-1};
    uint32_t pc = 1; size_t executed = 0, immediates = 0;
    int status = fa_jit_execute_sequence(&program, map, 4, &pc, 64, runtime, job, &executed, &immediates);
    const fa_JobValue* top = fa_JobStack_peek(&job->stack, 0);
    failed |= status != FA_RUNTIME_ERR_OUT_OF_MEMORY || job->stack.size != FA_JOB_STACK_MAX_DEPTH ||
              !top || top->payload.i32_value != 1 || executed != 2 || pc != 3;
    fa_JobStack_free(&job->stack); free(job); fa_Runtime_free(runtime);
    return failed;
}

/*
 * Compact programs for control-flow, call, and fusion coverage. Every program
 * runs twice: once through the plain decoder and once through warmed prepared
 * sequences. Status, operands, globals, memory, and instruction counts must
 * agree, so a delegate cannot drift from the reference path unnoticed.
 */
typedef struct {
    uint8_t type;
    uint8_t i32_locals;
    const uint8_t* code;
    size_t size;
} ProgramFunction;

typedef struct {
    uint8_t id;
    const uint8_t* payload;
    size_t size;
} ProgramSection;

typedef struct {
    ByteBuffer bytes;
    WasmModule* module;
    fa_Runtime* runtime;
    fa_Job* job;
} Program;

static void program_close(Program* program) {
    cleanup_job(program->runtime, program->job, program->module, &program->bytes, NULL);
    memset(program, 0, sizeof(*program));
}

static void program_eager_sequences(fa_JitConfig* config) {
    config->min_ram_bytes = 0;
    config->min_cpu_count = 1;
    config->min_executed_ops = 0;
    config->min_hot_loop_hits = 0;
    config->min_advantage_score = 0.0f;
    config->execute_sequences = true;
}

/* types is a raw type-section payload; extra sections are raw payloads too. */
static int program_open(Program* program,
                        const uint8_t* types, size_t types_size,
                        const ProgramFunction* functions, uint32_t function_count,
                        const ProgramSection* sections, size_t section_count,
                        int sequences) {
    memset(program, 0, sizeof(*program));
    test_set_env("FAYASM_MICROCODE", "1");
    const uint8_t header[] = {0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00};
    ByteBuffer payload = {0};
    int ok = bb_write_bytes(&program->bytes, header, sizeof(header)) &&
             bb_write_bytes(&payload, types, types_size) &&
             append_section(&program->bytes, SECTION_TYPE, &payload);
    /* An import section, if any, comes first and precedes the functions. */
    if (ok && section_count > 0 && sections[0].id == SECTION_IMPORT) {
        bb_reset(&payload);
        ok = bb_write_bytes(&payload, sections[0].payload, sections[0].size) &&
             append_section(&program->bytes, SECTION_IMPORT, &payload);
        sections++;
        section_count--;
    }
    bb_reset(&payload);
    ok = ok && bb_write_uleb(&payload, function_count);
    for (uint32_t i = 0; ok && i < function_count; ++i) ok = bb_write_byte(&payload, functions[i].type);
    ok = ok && append_section(&program->bytes, SECTION_FUNCTION, &payload);
    for (size_t i = 0; ok && i < section_count; ++i) {
        bb_reset(&payload);
        ok = bb_write_bytes(&payload, sections[i].payload, sections[i].size) &&
             append_section(&program->bytes, sections[i].id, &payload);
    }
    bb_reset(&payload);
    ok = ok && bb_write_uleb(&payload, function_count);
    for (uint32_t i = 0; ok && i < function_count; ++i) {
        const ProgramFunction* f = &functions[i];
        const uint32_t locals_size = f->i32_locals ? 3U : 1U;
        ok = bb_write_uleb(&payload, (uint32_t)f->size + locals_size) &&
             bb_write_byte(&payload, f->i32_locals ? 1U : 0U);
        if (ok && f->i32_locals) {
            ok = bb_write_byte(&payload, f->i32_locals) && bb_write_byte(&payload, VALTYPE_I32);
        }
        ok = ok && bb_write_bytes(&payload, f->code, f->size);
    }
    ok = ok && append_section(&program->bytes, SECTION_CODE, &payload);
    bb_free(&payload);
    ok = ok && run_job(&program->bytes, &program->runtime, &program->job, &program->module);
    if (!ok) {
        program_close(program);
        return 0;
    }
    if (sequences) {
        program_eager_sequences(&program->runtime->jit_context.config);
    } else {
        program->runtime->jit_context.config.min_advantage_score = 2.0f;
    }
    return 1;
}

/* Runs both programs and compares every observable outcome. */
static int program_step_matches(Program* actual, Program* expected, uint32_t function,
                                const fa_JobValue* args, uint32_t arg_count, int* status_out) {
    const int status = fa_Runtime_executeJobWithArgs(actual->runtime, actual->job, function, args, arg_count);
    const int reference = fa_Runtime_executeJobWithArgs(expected->runtime, expected->job, function, args, arg_count);
    if (status_out) *status_out = status;
    const fa_JobStack* a = &actual->job->stack;
    const fa_JobStack* b = &expected->job->stack;
    if (status != reference || a->size != b->size ||
        actual->runtime->jit_stats.executed_ops != expected->runtime->jit_stats.executed_ops) return 0;
    for (size_t i = 0; i < a->size; ++i) {
        const fa_JobValue* x = fa_JobStack_peek(a, i);
        const fa_JobValue* y = fa_JobStack_peek(b, i);
        if (x->kind != y->kind || x->bit_width != y->bit_width || x->is_signed != y->is_signed ||
            memcmp(&x->payload, &y->payload, sizeof(x->payload))) return 0;
    }
    for (uint32_t i = 0; i < actual->runtime->globals_count; ++i) {
        if (memcmp(&actual->runtime->globals[i].payload, &expected->runtime->globals[i].payload,
                   sizeof(fa_JobValuePayload))) return 0;
    }
    for (uint32_t i = 0; i < actual->runtime->memories_count; ++i) {
        const fa_RuntimeMemory* x = &actual->runtime->memories[i];
        const fa_RuntimeMemory* y = &expected->runtime->memories[i];
        if (x->size_bytes != y->size_bytes || memcmp(x->data, y->data, (size_t)x->size_bytes)) return 0;
    }
    return 1;
}

/* 0: (i32)->i32  1: ()->i32  2: ()->(i32,i64)  3: (i32)->(i32,i64) */
static const uint8_t kControlTypes[] = {
    4, 0x60,1,0x7F,1,0x7F, 0x60,0,1,0x7F, 0x60,0,2,0x7F,0x7E, 0x60,1,0x7F,2,0x7F,0x7E };
static const uint8_t kControlTable[] = {1, 0x70, 0, 4};
static const uint8_t kControlMemory[] = {1, 0, 1};
static const uint8_t kControlGlobal[] = {1, 0x7F, 1, 0x41, 0, 0x0B};
static const uint8_t kControlElements[] = {1, 0, 0x41, 0, 0x0B, 3, 1, 3, 6}; /* slot 3 stays null */
static const ProgramSection kControlSections[] = {
    {SECTION_TABLE, kControlTable, sizeof(kControlTable)},
    {SECTION_MEMORY, kControlMemory, sizeof(kControlMemory)},
    {SECTION_GLOBAL, kControlGlobal, sizeof(kControlGlobal)},
    {SECTION_ELEMENT, kControlElements, sizeof(kControlElements)}};

/* n < 2 ? n : fib(n-1) + fib(n-2) */
static const uint8_t kFib[] = {
    0x20,0, 0x41,2, 0x48, 0x04,0x7F, 0x20,0, 0x05,
    0x20,0, 0x41,1, 0x6B, 0x10,0, 0x20,0, 0x41,2, 0x6B, 0x10,0, 0x6A, 0x0B, 0x0B };
/* while (n) { switch (n&3) { case 0: a+=1; case 1: a*=3; default: } a^=n; n--; } */
static const uint8_t kSwitchLoop[] = {
    0x02,0x40, 0x03,0x40, 0x20,0, 0x45, 0x0D,1,
    0x02,0x40, 0x02,0x40, 0x02,0x40, 0x20,0, 0x41,3, 0x71, 0x0E,2,0,1,2, 0x0B,
    0x20,1, 0x41,1, 0x6A, 0x21,1, 0x0C,1, 0x0B,
    0x20,1, 0x41,3, 0x6C, 0x21,1, 0x0C,0, 0x0B,
    0x20,1, 0x20,0, 0x73, 0x21,1, 0x20,0, 0x41,1, 0x6B, 0x21,0, 0x0C,0,
    0x0B, 0x0B, 0x20,1, 0x0B };
/* A taken br_if carries (i32,i64) and discards the operand below them. */
static const uint8_t kMultiResult[] = {
    0x41,9, 0x02,2, 0x41,7, 0x20,0, 0x41,5, 0x6A, 0x20,0, 0xAC, 0x20,0, 0x0D,0,
    0x1A, 0x1A, 0x1A, 0x41,0x2A, 0x42,0x2B, 0x0B, 0xA7, 0x6A, 0x6A, 0x42,1, 0x0B };
/* loop (result i32): the back edge takes no values and drops the pending 5. */
static const uint8_t kLoopResult[] = {
    0x03,0x7F, 0x41,5, 0x20,0, 0x41,1, 0x6B, 0x22,0, 0x41,0, 0x4A, 0x0D,0,
    0x1A, 0x41,7, 0x0B, 0x0B };
static const uint8_t kGlobalLoop[] = {
    0x03,0x40, 0x23,0, 0x41,2, 0x6A, 0x24,0, 0x20,0, 0x41,1, 0x6B, 0x22,0, 0x41,0, 0x4A, 0x0D,0,
    0x0B, 0x23,0, 0x0B };
static const uint8_t kIndirect[] = { 0x20,0, 0x20,0, 0x41,3, 0x71, 0x11,0,0, 0x0B };
/* mem[n * 8192 + 3] = n, read back + 1: leaves the single page at n == 8 */
static const uint8_t kMemory[] = {
    0x20,0, 0x41,0x80,0xC0,0, 0x6C, 0x21,1, 0x20,1, 0x20,0, 0x36,2,3,
    0x20,1, 0x28,2,3, 0x41,1, 0x6A, 0x0B };
/* a += 100 / (n - 3) while n > 0: divides by zero once n reaches 3 */
static const uint8_t kDivideLoop[] = {
    0x03,0x40, 0x20,1, 0x41,0xE4,0, 0x20,0, 0x41,3, 0x6B, 0x6D, 0x6A, 0x21,1,
    0x20,0, 0x41,1, 0x6B, 0x22,0, 0x41,0, 0x4A, 0x0D,0, 0x0B, 0x20,1, 0x0B };
/* return from nested blocks above pending operands: max(n, 11) */
static const uint8_t kNestedReturn[] = {
    0x41,1, 0x41,2, 0x02,0x40, 0x03,0x40, 0x41,5, 0x20,0, 0x41,10, 0x4A, 0x04,0x40, 0x20,0, 0x0F, 0x0B,
    0x1A, 0x20,0, 0x41,1, 0x6A, 0x21,0, 0x0C,0, 0x0B, 0x0B, 0x6A, 0x0B };
static const uint8_t kIfUnreachable[] = {
    0x20,0, 0x41,5, 0x46, 0x04,0x40, 0x00, 0x0B,
    0x20,0, 0x41,1, 0x71, 0x04,0x7F, 0x41,0xE4,0, 0x05, 0x41,0xC8,1, 0x0B, 0x0B };
/* Reference-typed block results: null when the branch is taken, else ref.func. */
static const uint8_t kReferenceBlocks[] = {
    0x02,0x70, 0xD0,0x70, 0x20,0, 0x0D,0, 0x1A, 0xD2,1, 0x0B, 0xD1,
    0x02,0x6F, 0xD0,0x6F, 0x0B, 0xD1, 0x41,10, 0x6C, 0x6A, 0x0B };
static const uint8_t kInfiniteRecursion[] = { 0x20,0, 0x10,11, 0x0B };

#define PROGRAM_FN(type, locals, code) {type, locals, code, sizeof(code)}
static const ProgramFunction kControlFunctions[] = {
    PROGRAM_FN(0, 0, kFib), PROGRAM_FN(0, 1, kSwitchLoop), PROGRAM_FN(3, 0, kMultiResult),
    PROGRAM_FN(0, 0, kLoopResult), PROGRAM_FN(0, 0, kGlobalLoop), PROGRAM_FN(0, 0, kIndirect),
    PROGRAM_FN(0, 1, kMemory), PROGRAM_FN(0, 1, kDivideLoop), PROGRAM_FN(0, 0, kNestedReturn),
    PROGRAM_FN(0, 0, kIfUnreachable), PROGRAM_FN(0, 0, kReferenceBlocks), PROGRAM_FN(0, 0, kInfiniteRecursion)};
#define CONTROL_FUNCTION_COUNT (sizeof(kControlFunctions) / sizeof(kControlFunctions[0]))

static int control_program_open(Program* program, int sequences) {
    return program_open(program, kControlTypes, sizeof(kControlTypes),
                        kControlFunctions, (uint32_t)CONTROL_FUNCTION_COUNT,
                        kControlSections, sizeof(kControlSections) / sizeof(kControlSections[0]), sequences);
}

/* Independent C models, so parity cannot hide a mistake shared by both paths.
 * Returns the expected status; *value is the i32 result (first one for pairs). */
static int control_expected(uint32_t function, i32 n, i32* global, i32* value) {
    switch (function) {
        case 0: {
            i32 a = 0, b = 1;
            for (i32 i = 0; i < n; ++i) { const i32 next = a + b; a = b; b = next; }
            *value = a;
            return FA_RUNTIME_OK;
        }
        case 1: {
            u32 a = 0;
            for (u32 i = (u32)n; i; --i) {
                if ((i & 3U) == 0) a += 1U;
                else if ((i & 3U) == 1U) a *= 3U;
                a ^= i;
            }
            *value = (i32)a;
            return FA_RUNTIME_OK;
        }
        case 2: *value = n ? 9 + n + 5 + n : 9 + 42 + 43; return FA_RUNTIME_OK;
        case 3: *value = 7; return FA_RUNTIME_OK;
        case 4: *global += 2 * (n > 1 ? n : 1); *value = *global; return FA_RUNTIME_OK;
        case 5: {
            static const uint32_t targets[] = {1, 3, 6};
            return (n & 3) == 3 ? FA_RUNTIME_ERR_TRAP : control_expected(targets[n & 3], n, global, value);
        }
        case 6: *value = n + 1; return n < 8 ? FA_RUNTIME_OK : FA_RUNTIME_ERR_TRAP;
        case 7:
            *value = 0;
            if (n >= 3) return FA_RUNTIME_ERR_TRAP;
            do { *value += 100 / (n - 3); } while (--n > 0);
            return FA_RUNTIME_OK;
        case 8: *value = n > 11 ? n : 11; return FA_RUNTIME_OK;
        case 9: *value = n & 1 ? 100 : 200; return n == 5 ? FA_RUNTIME_ERR_TRAP : FA_RUNTIME_OK;
        case 10: *value = n ? 11 : 10; return FA_RUNTIME_OK;
        default: *value = 0; return FA_RUNTIME_ERR_TRAP;
    }
}

static int run_control_parity(uint32_t ops_per_chunk, uint32_t chunks, int code_cache) {
    Program actual, expected;
    if (!control_program_open(&actual, 1)) return 1;
    if (!control_program_open(&expected, 0)) { program_close(&actual); return 1; }
    actual.runtime->jit_context.config.max_ops_per_chunk = ops_per_chunk;
    actual.runtime->jit_context.config.max_chunks_per_function = chunks;
    if (!code_cache) actual.runtime->function_code_budget = 0;
    int failed = 0;
    i32 global = 0;
    for (int pass = 0; pass < 3 && !failed; ++pass) {
        for (uint32_t f = 0; f < CONTROL_FUNCTION_COUNT && !failed; ++f) {
            for (i32 n = 0; n <= 12 && !failed; ++n) {
                const fa_JobValue arg = test_i32_stack_value(n);
                i32 value = 0;
                int status = 0;
                const int want = control_expected(f, n, &global, &value);
                failed = !program_step_matches(&actual, &expected, f, &arg, 1, &status);
                const fa_JobValue* result = fa_JobStack_peek(&actual.job->stack, f == 2 ? 1 : 0);
                if ((want == FA_RUNTIME_OK) != (status == FA_RUNTIME_OK) ||
                    (want == FA_RUNTIME_OK && (!result || result->kind != fa_job_value_i32 ||
                                               result->payload.i32_value != value))) failed = 1;
                if (expected.runtime->jit_sequence_ops != 0) failed = 1;
                /* Warm full-size programs must stay in the executor. */
                if (pass == 2 && ops_per_chunk >= 512 && f != 9 && f != 11 &&
                    actual.runtime->jit_sequence_ops != actual.runtime->jit_stats.executed_ops) failed = 1;
                if (failed) {
                    fprintf(stderr, "control parity failed cap=%u function=%u n=%d pass=%d status=%d want=%d/%d ops=%llu/%llu\n",
                            ops_per_chunk * chunks, f, n, pass, status, want, value,
                            (unsigned long long)actual.runtime->jit_sequence_ops,
                            (unsigned long long)actual.runtime->jit_stats.executed_ops);
                }
            }
        }
    }
    program_close(&actual);
    program_close(&expected);
    return failed;
}

static int test_jit_sequence_control_parity(void) {
    return run_control_parity(512, 8, 1);
}

/* Tiny caps put the prepared/unprepared border at every instruction. */
static int test_jit_sequence_control_partial_programs(void) {
    for (uint32_t cap = 1; cap <= 72; ++cap) {
        if (run_control_parity(cap, 1, 1)) return 1;
    }
    return 0;
}

static int test_function_code_cache_disabled(void) {
    return run_control_parity(512, 8, 0);
}

/* Default hotness thresholds: call-heavy code without loops must warm up. */
static int test_jit_recursion_reaches_microcode(void) {
    Program program;
    if (!control_program_open(&program, 1)) return 1;
    const fa_JitConfig defaults = fa_jit_default_config();
    fa_JitConfig* config = &program.runtime->jit_context.config;
    config->min_executed_ops = defaults.min_executed_ops;
    config->min_hot_loop_hits = defaults.min_hot_loop_hits;
    config->min_advantage_score = defaults.min_advantage_score;
    const fa_JobValue arg = test_i32_stack_value(16);
    const int status = fa_Runtime_executeJobWithArgs(program.runtime, program.job, 0, &arg, 1);
    const fa_JobValue* value = fa_JobStack_peek(&program.job->stack, 0);
    const int failed = status != FA_RUNTIME_OK || !value || value->payload.i32_value != 987 ||
                       program.runtime->jit_sequence_ops * 2U < program.runtime->jit_stats.executed_ops;
    program_close(&program);
    return failed;
}

/* Two bodies that cannot be resident together call each other, so every call
 * evicts the caller's program while its frame is still live. */
static int test_jit_eviction_across_calls(void) {
    ByteBuffer code[2] = {{0}, {0}};
    ProgramFunction functions[2];
    for (uint8_t f = 0; f < 2; ++f) {
        /* Loop over the padding so prepared records run before the call. */
        const uint8_t head[] = {0x41,3, 0x21,1, 0x03,0x40};
        bb_write_bytes(&code[f], head, sizeof(head));
        for (int i = 0; i < 200; ++i) {
            const uint8_t pad[] = {0x41, 0, 0x1A};
            bb_write_bytes(&code[f], pad, sizeof(pad));
        }
        /* n ? other(n-1) + n : 0 */
        const uint8_t tail[] = {0x20,1, 0x41,1, 0x6B, 0x22,1, 0x0D,0, 0x0B,
                                0x20,0, 0x04,0x7F, 0x20,0, 0x41,1, 0x6B, 0x10,(uint8_t)(1U - f),
                                0x20,0, 0x6A, 0x05, 0x41,0, 0x0B, 0x0B};
        bb_write_bytes(&code[f], tail, sizeof(tail));
        functions[f].type = 0;
        functions[f].i32_locals = 1;
        functions[f].code = code[f].data;
        functions[f].size = code[f].size;
    }
    Program actual, expected;
    int failed = !program_open(&actual, kControlTypes, sizeof(kControlTypes), functions, 2, NULL, 0, 1);
    if (!failed && !program_open(&expected, kControlTypes, sizeof(kControlTypes), functions, 2, NULL, 0, 0)) {
        program_close(&actual);
        failed = 1;
    }
    if (!failed) {
        actual.runtime->jit_context.config.max_cache_percent = 0; /* 64 KiB floor */
        const fa_JobValue arg = test_i32_stack_value(20);
        uint64_t epoch = 0;
        for (int pass = 0; pass < 3 && !failed; ++pass) {
            epoch = actual.runtime->jit_program_epoch;
            failed = !program_step_matches(&actual, &expected, 0, &arg, 1, NULL);
            const fa_JobValue* value = fa_JobStack_peek(&actual.job->stack, 0);
            if (!value || value->payload.i32_value != 210 || actual.runtime->jit_cache_bytes > 64U * 1024U) failed = 1;
        }
        if (actual.runtime->jit_program_epoch < epoch + 20U || !actual.runtime->jit_sequence_ops) failed = 1;
        program_close(&actual);
        program_close(&expected);
    }
    bb_free(&code[0]);
    bb_free(&code[1]);
    return failed;
}

/* A long body warms up across several storage growths, then stays resident. */
static int test_jit_program_growth_keeps_records(void) {
    ByteBuffer code = {0};
    const int terms = 900;
    bb_write_byte(&code, 0x41); bb_write_sleb32(&code, 0);
    for (int i = 1; i <= terms; ++i) {
        bb_write_byte(&code, 0x41); bb_write_sleb32(&code, i); bb_write_byte(&code, 0x6A);
    }
    bb_write_byte(&code, 0x0B);
    const ProgramFunction function = {1, 0, code.data, code.size};
    Program program;
    int failed = !program_open(&program, kControlTypes, sizeof(kControlTypes), &function, 1, NULL, 0, 1);
    if (!failed) {
        /* Small-target RAM hints would cap the program below this body. */
        program.runtime->jit_context.probe.ram_bytes = 1024ULL * 1024ULL * 1024ULL;
        const uint64_t total = 2U * (uint64_t)terms + 2U;
        for (int pass = 0; pass < 3 && !failed; ++pass) {
            failed = !execute_expect_i32(program.runtime, program.job, 0, terms * (terms + 1) / 2) ||
                     program.runtime->jit_stats.executed_ops != total;
            const uint64_t grown = program.runtime->jit_program_prepare_calls;
            if (pass == 0 ? (grown == 0 || grown > 16U)
                          : (grown != 0 || program.runtime->jit_sequence_ops != total)) failed = 1;
        }
        program_close(&program);
    }
    bb_free(&code);
    return failed;
}

/* A batch limit may stop between any two records and must resume exactly. */
static int test_jit_sequence_batch_limit(void) {
    enum { VALUES = 40, OPS = 2 * VALUES - 1 };
    uint8_t opcodes[OPS];
    int32_t map[OPS + 1];
    for (int i = 0; i < OPS; ++i) opcodes[i] = i < VALUES ? 0x41 : 0x6A;
    for (int failed = 0, limit = 1; limit <= OPS + 1; ++limit) {
        fa_JitProgram program = {0};
        fa_Runtime* runtime = fa_Runtime_init();
        fa_Job* job = fa_Job_init();
        failed = !runtime || !job || !fa_jit_prepare_program_from_opcodes(opcodes, OPS, &program);
        for (int32_t i = 0; !failed && i < OPS; ++i) {
            const i32 value = i + 1;
            map[i] = i;
            program.ops[i].source_pc = (uint32_t)i;
            program.ops[i].next_pc = (uint32_t)i + 1U;
            if (i < VALUES) {
                memcpy(program.ops[i].immediate, &value, sizeof(value));
                program.ops[i].arg_count = 1;
                program.ops[i].arg_sizes[0] = program.ops[i].immediate_size = sizeof(value);
            }
        }
        map[OPS] = -1;
        uint32_t pc = 0;
        size_t total = 0;
        while (!failed && pc < OPS) {
            size_t executed = 0, immediates = 0;
            const uint32_t before = pc;
            const int status = fa_jit_execute_sequence(&program, map, OPS + 1, &pc, (size_t)limit,
                                                       runtime, job, &executed, &immediates);
            /* Fusion may finish the record in flight, never start another. */
            failed = status != FA_RUNTIME_OK || executed == 0 || executed > (size_t)limit + 3U || pc != before + executed;
            total += executed;
        }
        const fa_JobValue* value = job ? fa_JobStack_peek(&job->stack, 0) : NULL;
        if (!value || job->stack.size != 1 || value->payload.i32_value != VALUES * (VALUES + 1) / 2 || total != OPS) failed = 1;
        fa_jit_program_free(&program);
        if (job) fa_JobStack_free(&job->stack);
        free(job);
        fa_Runtime_free(runtime);
        if (failed) return 1;
    }
    return 0;
}

static int bb_write_const(ByteBuffer* code, const fa_JobValue* value) {
    switch (value->kind) {
        case fa_job_value_i32:
            return bb_write_byte(code, 0x41) && bb_write_sleb32(code, value->payload.i32_value);
        case fa_job_value_i64: {
            i64 v = value->payload.i64_value;
            if (!bb_write_byte(code, 0x42)) return 0;
            for (;;) {
                const uint8_t low = (uint8_t)((u64)v & 0x7FU);
                v = v < 0 ? ~(~v >> 7) : v >> 7;
                const int done = (v == 0 && !(low & 0x40U)) || (v == -1 && (low & 0x40U));
                if (!bb_write_byte(code, done ? low : (uint8_t)(low | 0x80U))) return 0;
                if (done) return 1;
            }
        }
        case fa_job_value_f32:
            return bb_write_byte(code, 0x43) &&
                   bb_write_bytes(code, (const uint8_t*)&value->payload.f32_value, sizeof(float));
        default:
            return bb_write_byte(code, 0x44) &&
                   bb_write_bytes(code, (const uint8_t*)&value->payload.f64_value, sizeof(double));
    }
}

/* Every binary operator with every operand source (register, local, constant,
 * call result still on the public stack) and result sink (stack, set, tee). */
static int test_jit_sequence_fused_binary_parity(void) {
    enum { SHAPES = 5, SINKS = 3, CASES = SHAPES * SINKS };
    int failed = 0;
    for (unsigned op = 0x46; op <= 0xA6 && !failed; ++op) {
        const uint8_t code = (uint8_t)op;
        if ((op >= 0x67 && op <= 0x69) || op == 0x50 || (op >= 0x79 && op <= 0x7B) ||
            (op >= 0x8B && op <= 0x91) || (op >= 0x99 && op <= 0x9F)) continue; /* unary */
        for (unsigned edge = 0; edge < 5 && !failed; ++edge) {
            fa_JobValue args[2] = {sequence_test_value(code, edge, 0), sequence_test_value(code, edge, 1)};
            args[0].is_signed = args[1].is_signed = args[0].kind <= fa_job_value_i64;
            const uint8_t operand = (uint8_t)(0x80U - args[0].kind); /* i32..f64 = 0x7F..0x7C */
            const uint8_t result = op <= 0x66 ? (uint8_t)VALTYPE_I32 : operand;
            /* 0: (T,T)->R   1: (T)->T */
            const uint8_t types[] = {2, 0x60,2,operand,operand,1,result, 0x60,1,operand,1,operand};
            ByteBuffer bodies[CASES + 1];
            ProgramFunction functions[CASES + 1];
            memset(bodies, 0, sizeof(bodies));
            for (unsigned i = 0; i < CASES; ++i) {
                ByteBuffer* b = &bodies[i];
                const uint8_t first[] = {0x20, 0}, second[] = {0x20, 1}, nop = 0x01;
                const uint8_t call[] = {0x10, CASES};
                bb_write_bytes(b, first, 2);
                switch (i / SINKS) {
                    case 0: bb_write_byte(b, nop); bb_write_bytes(b, second, 2); break;
                    case 1: bb_write_byte(b, nop); bb_write_const(b, &args[1]); break;
                    case 2: bb_write_bytes(b, second, 2); break;
                    case 3: bb_write_const(b, &args[1]); break;
                    default: bb_write_bytes(b, call, 2); bb_write_bytes(b, second, 2); break;
                }
                bb_write_byte(b, code);
                /* Sinks reuse parameter 0 when the types agree, else local 2. */
                const uint8_t slot = result == operand ? 0 : 2;
                if (i % SINKS == 1) {
                    const uint8_t set[] = {0x21, slot, 0x20, slot};
                    bb_write_bytes(b, set, sizeof(set));
                } else if (i % SINKS == 2) {
                    const uint8_t tee[] = {0x22, slot, 0x1A, 0x20, slot};
                    bb_write_bytes(b, tee, sizeof(tee));
                }
                bb_write_byte(b, 0x0B);
                functions[i].type = 0;
                functions[i].i32_locals = 1;
            }
            const uint8_t identity[] = {0x20, 0, 0x0B};
            bb_write_bytes(&bodies[CASES], identity, sizeof(identity));
            functions[CASES].type = 1;
            functions[CASES].i32_locals = 0;
            for (unsigned i = 0; i <= CASES; ++i) {
                functions[i].code = bodies[i].data;
                functions[i].size = bodies[i].size;
            }
            Program actual, expected;
            failed = !program_open(&actual, types, sizeof(types), functions, CASES + 1, NULL, 0, 1);
            if (!failed && !program_open(&expected, types, sizeof(types), functions, CASES + 1, NULL, 0, 0)) {
                program_close(&actual);
                failed = 1;
            }
            for (unsigned i = 0; i < CASES && !failed; ++i) {
                for (int pass = 0; pass < 4 && !failed; ++pass) {
                    failed = !program_step_matches(&actual, &expected, i, args, 2, NULL);
                }
                if (failed) fprintf(stderr, "fused parity failed opcode=%02x edge=%u shape=%u sink=%u\n",
                                    op, edge, i / SINKS, i % SINKS);
            }
            program_close(&actual);
            program_close(&expected);
            for (unsigned i = 0; i <= CASES; ++i) bb_free(&bodies[i]);
        }
    }
    return failed;
}

static int test_jit_sequence_fused_load_parity(void) {
    ByteBuffer bodies[14];
    ProgramFunction functions[14];
    memset(bodies, 0, sizeof(bodies));
    uint8_t types[1 + 14 * 5] = {14};
    for (uint8_t i = 0; i < 14; ++i) {
        static const uint8_t results[] = {0x7F,0x7E,0x7D,0x7C,0x7F,0x7F,0x7F,0x7F,0x7E,0x7E,0x7E,0x7E,0x7E,0x7E};
        const uint8_t type[] = {0x60, 1, 0x7F, 1, results[i]};
        memcpy(types + 1 + i * 5U, type, sizeof(type));
        const uint8_t code[] = {0x20, 0, (uint8_t)(0x28 + i), 0, 3, 0x0B};
        bb_write_bytes(&bodies[i], code, sizeof(code));
        functions[i].type = i;
        functions[i].i32_locals = 0;
        functions[i].code = bodies[i].data;
        functions[i].size = bodies[i].size;
    }
    const ProgramSection memory = {SECTION_MEMORY, kControlMemory, sizeof(kControlMemory)};
    Program actual, expected;
    int failed = !program_open(&actual, types, sizeof(types), functions, 14, &memory, 1, 1);
    if (!failed && !program_open(&expected, types, sizeof(types), functions, 14, &memory, 1, 0)) {
        program_close(&actual);
        failed = 1;
    }
    if (!failed) {
        for (size_t i = 0; i < 65536; ++i) {
            actual.runtime->memories[0].data[i] = expected.runtime->memories[0].data[i] = (uint8_t)(i * 37U + 11U);
        }
        static const i32 addresses[] = {0, 1, 65536 - 11, 65536 - 4, 65536 - 3, 65536, -1, 9};
        for (uint32_t f = 0; f < 14 && !failed; ++f) {
            for (size_t i = 0; i < sizeof(addresses) / sizeof(addresses[0]) && !failed; ++i) {
                const fa_JobValue arg = test_i32_stack_value(addresses[i]);
                failed = !program_step_matches(&actual, &expected, f, &arg, 1, NULL);
                if (failed) fprintf(stderr, "fused load parity failed opcode=%02x address=%d\n", 0x28 + f, addresses[i]);
            }
        }
        program_close(&actual);
        program_close(&expected);
    }
    for (int i = 0; i < 14; ++i) bb_free(&bodies[i]);
    return failed;
}

/* Fused records skip intermediate pushes. Near the operand cap they must still
 * fail on exactly the instruction that the unfused program fails on. The
 * callees fuse while the stack is shallow, then run again just below the cap. */
static int test_jit_sequence_fused_depth_cap(void) {
    static const uint8_t two_locals[] = {0x20,0, 0x20,0, 0x6A, 0x0B};
    static const uint8_t register_local[] = {0x20,0, 0x01, 0x20,0, 0x6A, 0x0B};
    static const uint8_t register_const[] = {0x20,0, 0x01, 0x41,21, 0x6A, 0x0B};
    int failed = 0;
    for (size_t room = 0; room <= 3 && !failed; ++room) {
        for (uint8_t callee = 1; callee <= 3 && !failed; ++callee) {
            ByteBuffer code = {0};
            const uint8_t one[] = {0x41, 1};
            for (size_t i = 0; i + room < FA_JOB_STACK_MAX_DEPTH; ++i) bb_write_bytes(&code, one, sizeof(one));
            const uint8_t tail[] = {0x20,0, 0x10,callee, 0x0F, 0x0B};
            bb_write_bytes(&code, tail, sizeof(tail));
            const ProgramFunction functions[] = {
                {0, 0, code.data, code.size}, PROGRAM_FN(0, 0, two_locals),
                PROGRAM_FN(0, 0, register_local), PROGRAM_FN(0, 0, register_const)};
            Program actual, expected;
            failed = !program_open(&actual, kControlTypes, sizeof(kControlTypes), functions, 4, NULL, 0, 1);
            if (!failed && !program_open(&expected, kControlTypes, sizeof(kControlTypes), functions, 4, NULL, 0, 0)) {
                program_close(&actual);
                failed = 1;
            }
            if (!failed) {
                const fa_JobValue arg = test_i32_stack_value(21);
                int status = 0;
                for (int pass = 0; pass < 4 && !failed; ++pass) {
                    failed = !program_step_matches(&actual, &expected, callee, &arg, 1, &status) || status != FA_RUNTIME_OK;
                }
                failed = failed || !program_step_matches(&actual, &expected, 0, &arg, 1, &status) ||
                         (status == FA_RUNTIME_OK) != (room >= 2);
                if (failed) fprintf(stderr, "fused depth cap failed room=%zu callee=%u\n", room, callee);
                program_close(&actual);
                program_close(&expected);
            }
            bb_free(&code);
        }
    }
    return failed;
}

/* Reference globals start as null, as a function, or as a copy of another. */
static int test_global_reference_initializers(void) {
    static const uint8_t globals[] = {
        4, 0x6F,0,0xD0,0x6F,0x0B, 0x70,1,0xD0,0x70,0x0B, 0x70,0,0xD2,1,0x0B, 0x70,1,0x23,2,0x0B };
    /* 0: is_null(g0) + 10 * is_null(g1) + 100 * is_null(g2), then g1 = g3 */
    static const uint8_t check[] = {
        0x23,0, 0xD1, 0x23,1, 0xD1, 0x41,10, 0x6C, 0x6A, 0x23,2, 0xD1, 0x41,0xE4,0, 0x6C, 0x6A,
        0x23,3, 0x24,1, 0x0B };
    static const uint8_t other[] = {0x41,0, 0x0B};
    const ProgramFunction functions[] = {PROGRAM_FN(1, 0, check), PROGRAM_FN(1, 0, other)};
    const ProgramSection section = {SECTION_GLOBAL, globals, sizeof(globals)};
    Program program;
    if (!program_open(&program, kControlTypes, sizeof(kControlTypes), functions, 2, &section, 1, 1)) return 1;
    uint32_t function_index = 0;
    int failed = !execute_expect_i32(program.runtime, program.job, 0, 11) ||
                 !execute_expect_i32(program.runtime, program.job, 0, 1) ||
                 !fa_funcref_decode_u32(program.runtime->globals[1].payload.ref_value, &function_index) ||
                 function_index != 1;
    program_close(&program);

    /* Wrong null type, ref.func in an externref, and a function past the end. */
    static const uint8_t invalid[][6] = {
        {1, 0x70,0,0xD0,0x6F,0x0B}, {1, 0x6F,0,0xD2,1,0x0B}, {1, 0x70,0,0xD2,2,0x0B}};
    for (size_t i = 0; i < sizeof(invalid) / sizeof(invalid[0]) && !failed; ++i) {
        const ProgramSection bad = {SECTION_GLOBAL, invalid[i], sizeof(invalid[i])};
        if (program_open(&program, kControlTypes, sizeof(kControlTypes), functions, 2, &bad, 1, 1)) {
            program_close(&program);
            failed = 1;
        }
    }
    return failed;
}

/* env.v is an imported mutable v128; the rest cover every other value type. */
static const uint8_t kStateImports[] = {1, 1,'m', 1,'v', 3, VALTYPE_V128, 1};
/* 0: funcref 4..8   1: externref 2 */
static const uint8_t kStateTables[] = {2, 0x70, 1, 4, 8, 0x6F, 0, 2};
static const uint8_t kStateGlobals[] = {
    7, 0x7F,1,0x41,1,0x0B, 0x7E,1,0x42,2,0x0B, 0x7D,1,0x43,0,0,0,0,0x0B, 0x7C,1,0x44,0,0,0,0,0,0,0,0,0x0B,
    0x7F,0,0x41,55,0x0B, 0x6F,1,0xD0,0x6F,0x0B, 0x70,1,0xD0,0x70,0x0B };
static const ProgramSection kStateSections[] = {
    {SECTION_IMPORT, kStateImports, sizeof(kStateImports)},
    {SECTION_TABLE, kStateTables, sizeof(kStateTables)},
    {SECTION_GLOBAL, kStateGlobals, sizeof(kStateGlobals)}};
enum { STATE_V128, STATE_I32, STATE_I64, STATE_F32, STATE_F64, STATE_CONST, STATE_EXTERN, STATE_FUNC, STATE_GLOBALS };

static int state_program_open(Program* program) {
    /* 0: call through the table slot n   1: n + 1   2: n * 2 */
    static const uint8_t dispatch[] = {0x20,0, 0x20,0, 0x11,0,0, 0x0B};
    static const uint8_t increment[] = {0x20,0, 0x41,1, 0x6A, 0x0B};
    static const uint8_t twice[] = {0x20,0, 0x41,2, 0x6C, 0x0B};
    const ProgramFunction functions[] = {
        PROGRAM_FN(0, 0, dispatch), PROGRAM_FN(0, 0, increment), PROGRAM_FN(0, 0, twice)};
    return program_open(program, kControlTypes, sizeof(kControlTypes), functions, 3, kStateSections, 3, 1);
}

static int state_dispatch(Program* program, i32 slot, i32* value) {
    const fa_JobValue arg = test_i32_stack_value(slot);
    const int status = fa_Runtime_executeJobWithArgs(program->runtime, program->job, 0, &arg, 1);
    const fa_JobValue* result = fa_JobStack_peek(&program->job->stack, 0);
    *value = result && status == FA_RUNTIME_OK ? result->payload.i32_value : -1;
    return status;
}

/* Tables survive a simulated reboot: size after growth, nulls, and functions. */
static int test_spill_envelope_table_roundtrip(void) {
    Program source, target;
    if (!state_program_open(&source)) return 1;
    if (!state_program_open(&target)) { program_close(&source); return 1; }
    int failed = 1;
    uint8_t blob[128], bad[sizeof(blob)];
    size_t size = 0, written = 0;
    fa_RuntimeTable* table = &source.runtime->tables[0];
    fa_RuntimeTable* restored = &target.runtime->tables[0];
    /* Same allocation and limits as table.grow by one. */
    fa_ptr* grown = (fa_ptr*)calloc(5, sizeof(fa_ptr));
    if (!grown) goto done;
    free(table->data);
    table->data = grown;
    table->size = 5;
    if (!fa_funcref_encode_u32(1, &grown[1]) || !fa_funcref_encode_u32(2, &grown[4])) goto done;

    size = fa_Runtime_serializedTableSize(source.runtime, 0);
    if (size != FA_SPILL_HEADER_BYTES + FA_SPILL_TABLE_BODY_HEADER_BYTES + 5U * 4U || size > sizeof(blob)) goto done;
    if (fa_Runtime_serializeTable(source.runtime, 0, blob, size - 1, &written) || written != 0) goto done;
    if (!fa_Runtime_serializeTable(source.runtime, 0, blob, sizeof(blob), &written) || written != size) goto done;
    {
        static const uint8_t layout[] = {'F','Y','S','M', 1,0, 3,0, 36,0,0,0,0,0,0,0,
                                         0x70,1,0,0, 5,0,0,0, 8,0,0,0, 0,0,0,0,
                                         0,0,0,0, 2,0,0,0, 0,0,0,0, 0,0,0,0, 3,0,0,0};
        if (size != sizeof(layout) || memcmp(blob, layout, sizeof(layout))) goto done;
    }

    /* Every rejected blob must leave the target exactly as it was. */
    for (size_t cut = 0; cut < size; ++cut) {
        if (fa_Runtime_deserializeTable(target.runtime, 0, blob, cut)) goto done;
    }
    {
        /* magic, version, kind, payload, elem type, has_max, size below the
         * initial 4, size above the payload, max, then a function past the end */
        static const struct { size_t offset; uint8_t value; } corruptions[] = {
            {0, 'X'}, {4, 9}, {6, FA_SPILL_KIND_GLOBALS}, {8, 32}, {16, 0x6F}, {17, 0}, {20, 3}, {20, 6}, {24, 7}, {48, 4}};
        for (size_t i = 0; i < sizeof(corruptions) / sizeof(corruptions[0]); ++i) {
            memcpy(bad, blob, size);
            bad[corruptions[i].offset] = corruptions[i].value;
            if (fa_Runtime_deserializeTable(target.runtime, 0, bad, size)) goto done;
        }
    }
    if (restored->size != 4 || restored->data[1] != 0) goto done;
    restored->is_host = true; /* host buffers are never replaced */
    if (fa_Runtime_deserializeTable(target.runtime, 0, blob, size)) goto done;
    restored->is_host = false;
    if (fa_Runtime_deserializeTable(target.runtime, 1, blob, size) ||
        fa_Runtime_deserializeTable(target.runtime, 2, blob, size)) goto done;

    if (!fa_Runtime_deserializeTable(target.runtime, 0, blob, size) || restored->size != 5) goto done;
    {
        i32 value = 0;
        if (state_dispatch(&target, 1, &value) != FA_RUNTIME_OK || value != 2 ||
            state_dispatch(&target, 4, &value) != FA_RUNTIME_OK || value != 8 ||
            state_dispatch(&target, 0, &value) == FA_RUNTIME_OK ||
            state_dispatch(&target, 5, &value) == FA_RUNTIME_OK) goto done;
    }

    /* Externref tables persist only while every element is null. */
    size = fa_Runtime_serializedTableSize(source.runtime, 1);
    if (!fa_Runtime_serializeTable(source.runtime, 1, blob, sizeof(blob), &written) || written != size ||
        !fa_Runtime_deserializeTable(target.runtime, 1, blob, size)) goto done;
    blob[size - 4] = 1;
    if (fa_Runtime_deserializeTable(target.runtime, 1, blob, size)) goto done;
    source.runtime->tables[1].data[1] = (fa_ptr)&source;
    if (fa_Runtime_serializeTable(source.runtime, 1, blob, sizeof(blob), &written) || written != 0) goto done;
    failed = 0;
done:
    program_close(&source);
    program_close(&target);
    return failed;
}

static int test_spill_envelope_globals_roundtrip(void) {
    Program source, target;
    if (!state_program_open(&source)) return 1;
    if (!state_program_open(&target)) { program_close(&source); return 1; }
    int failed = 1;
    uint8_t blob[256], bad[sizeof(blob)];
    size_t written = 0;
    const size_t records = FA_SPILL_HEADER_BYTES + FA_SPILL_GLOBALS_BODY_HEADER_BYTES;
    const size_t size = fa_Runtime_serializedGlobalsSize(source.runtime);
    fa_JobValue* from = source.runtime->globals;
    fa_JobValue* to = target.runtime->globals;
    fa_JobValue before[STATE_GLOBALS];
    if (source.runtime->globals_count != STATE_GLOBALS || size > sizeof(blob) ||
        size != records + STATE_GLOBALS * FA_SPILL_GLOBAL_RECORD_BYTES) goto done;
    from[STATE_V128].payload.v128_value.low = 0x0102030405060708ULL;
    from[STATE_V128].payload.v128_value.high = 0x1112131415161718ULL;
    from[STATE_I32].payload.i32_value = -123456;
    from[STATE_I64].payload.i64_value = INT64_MIN + 5;
    from[STATE_F32].payload.f32_value = -0.0f;
    from[STATE_F64].payload.f64_value = NAN;
    from[STATE_CONST].payload.i32_value = 77; /* not module state: must not travel */
    if (!fa_funcref_encode_u32(2, &from[STATE_FUNC].payload.ref_value)) goto done;

    if (fa_Runtime_serializeGlobals(source.runtime, blob, size - 1, &written) || written != 0) goto done;
    if (!fa_Runtime_serializeGlobals(source.runtime, blob, sizeof(blob), &written) || written != size) goto done;
    {
        const uint8_t* i32_record = blob + records + STATE_I32 * FA_SPILL_GLOBAL_RECORD_BYTES;
        static const uint8_t layout[] = {0x7F,1,0,0,0,0,0,0, 0xC0,0x1D,0xFE,0xFF, 0,0,0,0,0,0,0,0,0,0,0,0};
        if (fa_spill_get_u16(blob + 6) != FA_SPILL_KIND_GLOBALS || memcmp(i32_record, layout, sizeof(layout))) goto done;
    }

    memcpy(before, to, sizeof(before));
    for (size_t cut = 0; cut < size; ++cut) {
        if (fa_Runtime_deserializeGlobals(target.runtime, blob, cut)) goto done;
    }
    {
        /* The last record is the funcref, so earlier values would already have
         * been written if validation and commit were mixed. */
        const size_t last = records + STATE_FUNC * FA_SPILL_GLOBAL_RECORD_BYTES;
        const size_t external = records + STATE_EXTERN * FA_SPILL_GLOBAL_RECORD_BYTES;
        const struct { size_t offset; uint8_t value; } corruptions[] = {
            {0, 'X'}, {4, 9}, {6, FA_SPILL_KIND_TABLE}, {8, 1}, {16, 7}, {records, 0x7F},
            {records + 1, 0}, {last, 0x6F}, {last + 8, 4}, {last + 11, 0xFF}, {external + 8, 1}};
        for (size_t i = 0; i < sizeof(corruptions) / sizeof(corruptions[0]); ++i) {
            memcpy(bad, blob, size);
            bad[corruptions[i].offset] = corruptions[i].value;
            if (fa_Runtime_deserializeGlobals(target.runtime, bad, size)) goto done;
        }
    }
    if (memcmp(before, to, sizeof(before))) goto done;

    if (!fa_Runtime_deserializeGlobals(target.runtime, blob, size) || to[STATE_CONST].payload.i32_value != 55) goto done;
    for (int i = 0; i < STATE_GLOBALS; ++i) {
        if (i != STATE_CONST && (to[i].kind != from[i].kind ||
            memcmp(&to[i].payload, &from[i].payload, from[i].bit_width / 8U))) goto done;
    }
    from[STATE_EXTERN].payload.ref_value = (fa_ptr)&source;
    if (fa_Runtime_serializeGlobals(source.runtime, blob, sizeof(blob), &written) || written != 0) goto done;
    failed = 0;
done:
    program_close(&source);
    program_close(&target);
    return failed;
}

/* A binding made before attach must survive attach and later re-attach. */
static int test_host_bind_before_attach(void) {
    static const uint8_t bytes[] = {
        0,'a','s','m',1,0,0,0, 1,7,1,0x60,2,0x7F,0x7F,1,0x7F,
        2,16,1,3,'e','n','v',8,'h','o','s','t','_','a','d','d',0,0,
        3,2,1,0, 10,10,1,8,0, 0x20,0, 0x20,1, 0x10,0, 0x0B };
    WasmModule* module = load_module_from_bytes(bytes, sizeof(bytes));
    fa_Runtime* runtime = fa_Runtime_init();
    int failed = !module || !runtime ||
                 fa_Runtime_bindHostFunction(runtime, "env", "host_add", host_add, NULL) != FA_RUNTIME_OK;
    for (int attach = 0; attach < 2 && !failed; ++attach) {
        failed = fa_Runtime_attachModule(runtime, module) != FA_RUNTIME_OK;
        fa_Job* job = failed ? NULL : fa_Runtime_createJob(runtime);
        const fa_JobValue args[] = {test_i32_stack_value(30), test_i32_stack_value(12)};
        const fa_JobValue* value = NULL;
        if (!job || fa_Runtime_executeJobWithArgs(runtime, job, 1, args, 2) != FA_RUNTIME_OK ||
            !(value = fa_JobStack_peek(&job->stack, 0)) || value->payload.i32_value != 42) failed = 1;
    }
    cleanup_job(runtime, NULL, module, NULL, NULL);
    return failed;
}

static int test_jit_probe_snapshot(void) {
    fa_JitContext ctx; fa_jit_context_init(&ctx, NULL);
    const fa_JitProbe snapshot = {1024U * 1024U, 1, true};
    ctx.probe = snapshot;
    fa_JitStats stats = {100000,100000,100};
    fa_jit_context_update(&ctx, &stats);
    return ctx.probe.ram_bytes != snapshot.ram_bytes || ctx.probe.cpu_count != snapshot.cpu_count || !ctx.probe.ok;
}

static int test_jit_program_opcode_roundtrip(void) {
    const uint8_t opcodes[] = { 0x6A, 0x8B, 0x1B };
    fa_JitProgram prepared = {0};
    fa_jit_program_init(&prepared);
    if (!fa_jit_prepare_program_from_opcodes(opcodes, sizeof(opcodes), &prepared)) {
        return 1;
    }

    /* Bound bytecode is deliberately absent from the opcode-only format. */
    prepared.ops[0].immediate_size = 8;
    memset(prepared.ops[0].immediate, 0xA5, 8);
    prepared.ops[0].next_pc = 1234;
    uint8_t serialized[sizeof(opcodes)] = {0};
    size_t serialized_count = 0;
    if (!fa_jit_program_export_opcodes(&prepared, serialized, sizeof(serialized), &serialized_count) ||
        serialized_count != sizeof(opcodes) ||
        memcmp(serialized, opcodes, sizeof(opcodes)) != 0) {
        fa_jit_program_free(&prepared);
        return 1;
    }

    fa_JitProgram restored = {0};
    fa_jit_program_init(&restored);
    if (!fa_jit_program_import_opcodes(serialized, serialized_count, &restored)) {
        fa_jit_program_free(&prepared);
        return 1;
    }
    if (restored.count != prepared.count) {
        fa_jit_program_free(&restored);
        fa_jit_program_free(&prepared);
        return 1;
    }
    for (size_t i = 0; i < restored.count; ++i) {
        if (!restored.ops[i].descriptor ||
            restored.ops[i].descriptor->id != opcodes[i] ||
            restored.ops[i].step_count == 0 || restored.ops[i].immediate_size != 0 ||
            restored.ops[i].next_pc != 0) {
            fa_jit_program_free(&restored);
            fa_jit_program_free(&prepared);
            return 1;
        }
    }

    fa_jit_program_free(&restored);
    fa_jit_program_free(&prepared);
    return 0;
}

/* Exercises the versioned spill envelope for JIT programs: serialize -> inspect
   header -> deserialize -> opcode/microcode equivalence, plus rejection of
   corrupted magic, wrong kind, and truncated blobs. */
static int test_spill_envelope_jit_roundtrip(void) {
    const uint8_t opcodes[] = { 0x6A, 0x8B, 0x1B, 0x67 };
    fa_JitProgram prepared = {0};
    fa_jit_program_init(&prepared);
    if (!fa_jit_prepare_program_from_opcodes(opcodes, sizeof(opcodes), &prepared)) {
        return 1;
    }

    size_t needed = fa_jit_program_serialized_size(&prepared);
    if (needed != FA_SPILL_HEADER_BYTES + sizeof(opcodes)) {
        fa_jit_program_free(&prepared);
        return 1;
    }

    uint8_t blob[FA_SPILL_HEADER_BYTES + sizeof(opcodes)] = {0};
    size_t written = 0;
    /* Undersized buffer must be rejected before any bytes are written. */
    if (fa_jit_program_serialize(&prepared, blob, needed - 1, &written) || written != 0) {
        fa_jit_program_free(&prepared);
        return 1;
    }
    if (!fa_jit_program_serialize(&prepared, blob, sizeof(blob), &written) || written != needed) {
        fa_jit_program_free(&prepared);
        return 1;
    }

    /* Header fields are little-endian and self-describing. */
    if (fa_spill_get_u32(blob) != FA_SPILL_MAGIC ||
        fa_spill_get_u16(blob + 4) != (uint16_t)FA_SPILL_VERSION ||
        fa_spill_get_u16(blob + 6) != (uint16_t)FA_SPILL_KIND_JIT_OPCODES ||
        fa_spill_get_u64(blob + 8) != sizeof(opcodes)) {
        fa_jit_program_free(&prepared);
        return 1;
    }

    fa_JitProgram restored = {0};
    fa_jit_program_init(&restored);
    if (!fa_jit_program_deserialize(blob, written, &restored) ||
        restored.count != prepared.count) {
        fa_jit_program_free(&restored);
        fa_jit_program_free(&prepared);
        return 1;
    }
    for (size_t i = 0; i < restored.count; ++i) {
        if (!restored.ops[i].descriptor ||
            restored.ops[i].descriptor->id != opcodes[i] ||
            restored.ops[i].step_count == 0) {
            fa_jit_program_free(&restored);
            fa_jit_program_free(&prepared);
            return 1;
        }
    }
    fa_jit_program_free(&restored);

    /* Corrupted magic must be rejected. */
    uint8_t bad_magic[sizeof(blob)];
    memcpy(bad_magic, blob, sizeof(blob));
    bad_magic[0] ^= 0xFFu;
    fa_JitProgram reject = {0};
    fa_jit_program_init(&reject);
    if (fa_jit_program_deserialize(bad_magic, written, &reject)) {
        fa_jit_program_free(&reject);
        fa_jit_program_free(&prepared);
        return 1;
    }

    /* Wrong version must be rejected. */
    uint8_t bad_version[sizeof(blob)];
    memcpy(bad_version, blob, sizeof(blob));
    fa_spill_put_u16(bad_version + 4, (uint16_t)(FA_SPILL_VERSION + 1u));
    if (fa_jit_program_deserialize(bad_version, written, &reject)) {
        fa_jit_program_free(&reject);
        fa_jit_program_free(&prepared);
        return 1;
    }

    /* A memory blob must not deserialize as a JIT program (kind mismatch). */
    uint8_t wrong_kind[sizeof(blob)];
    memcpy(wrong_kind, blob, sizeof(blob));
    fa_spill_put_u16(wrong_kind + 6, (uint16_t)FA_SPILL_KIND_MEMORY);
    if (fa_jit_program_deserialize(wrong_kind, written, &reject)) {
        fa_jit_program_free(&reject);
        fa_jit_program_free(&prepared);
        return 1;
    }

    /* Truncated buffer (header only) must be rejected. */
    if (fa_jit_program_deserialize(blob, FA_SPILL_HEADER_BYTES, &reject)) {
        fa_jit_program_free(&reject);
        fa_jit_program_free(&prepared);
        return 1;
    }

    fa_jit_program_free(&prepared);
    return 0;
}

/* Real-WASM validation: load a compiled module, execute it so the runtime
   records + microcode-compiles the real opcode stream, then drive the live
   spill hook through the versioned JIT envelope and confirm the persisted blob
   round-trips back to an equivalent, re-microcoded program. */
static int test_spill_envelope_jit_real_wasm(void) {
    char path[PATH_MAX] = {0};
    if (!resolve_wasm_sample_path("control_flow.wasm", path, sizeof(path))) {
        printf("SKIP: test_spill_envelope_jit_real_wasm (build wasm_samples first)\n");
        return 0;
    }

    test_set_env("FAYASM_MICROCODE", "1");
    if (!fa_ops_microcode_enabled()) {
        return 1;
    }

    WasmModule* module = load_module_from_path(path, 1);
    if (!module) {
        return 1;
    }
    const char* exports[] = { "sample_loop_sum", "_sample_loop_sum" };
    uint32_t function_index = 0;
    if (!module_find_exported_function(module, exports, sizeof(exports) / sizeof(exports[0]),
                                       &function_index)) {
        wasm_module_free(module);
        return 1;
    }

    fa_Runtime* runtime = fa_Runtime_init();
    if (!runtime) {
        wasm_module_free(module);
        return 1;
    }
    /* Lower JIT thresholds so a single execution prepares the microcode. */
    runtime->jit_context.config.min_ram_bytes = 0;
    runtime->jit_context.config.min_cpu_count = 1;
    runtime->jit_context.config.min_hot_loop_hits = 0;
    runtime->jit_context.config.min_executed_ops = 1;
    runtime->jit_context.config.min_advantage_score = 0.0f;

    if (fa_Runtime_attachModule(runtime, module) != FA_RUNTIME_OK) {
        fa_Runtime_free(runtime);
        wasm_module_free(module);
        return 1;
    }
    fa_Job* job = fa_Runtime_createJob(runtime);
    if (!job) {
        fa_Runtime_free(runtime);
        wasm_module_free(module);
        return 1;
    }

    SpillEnvelopeState state = {0};
    fa_RuntimeSpillHooks hooks = { spill_envelope_jit_hook, NULL, NULL, NULL, &state };
    fa_Runtime_setSpillHooks(runtime, &hooks);

    /* Execute the real module (also validates correct execution: loop sum). */
    if (fa_Runtime_executeJob(runtime, job, function_index) != FA_RUNTIME_OK) {
        cleanup_job(runtime, job, module, NULL, NULL);
        return 1;
    }

    /* Spill the prepared program -> fires the validating envelope hook. */
    if (fa_Runtime_jitSpillProgram(runtime, function_index) != FA_RUNTIME_OK) {
        cleanup_job(runtime, job, module, NULL, NULL);
        return 1;
    }

    int ok = (state.spill_calls > 0 &&
              state.validation_ok == 1 &&
              state.header_magic_ok == 1u &&
              state.opcode_count > 0 &&
              state.blob_size == FA_SPILL_HEADER_BYTES + state.opcode_count);
    cleanup_job(runtime, job, module, NULL, NULL);
    return ok ? 0 : 1;
}

static int test_host_import_call(void) {
    ByteBuffer imports = {0};
    if (!bb_write_uleb(&imports, 1)) {
        bb_free(&imports);
        return 1;
    }
    if (!bb_write_string(&imports, "env") || !bb_write_string(&imports, "host_add")) {
        bb_free(&imports);
        return 1;
    }
    if (!bb_write_byte(&imports, 0) || !bb_write_uleb(&imports, 0)) {
        bb_free(&imports);
        return 1;
    }

    ByteBuffer instructions = {0};
    if (!bb_write_byte(&instructions, 0x41) || !bb_write_sleb32(&instructions, 7)) {
        bb_free(&imports);
        bb_free(&instructions);
        return 1;
    }
    if (!bb_write_byte(&instructions, 0x41) || !bb_write_sleb32(&instructions, 5)) {
        bb_free(&imports);
        bb_free(&instructions);
        return 1;
    }
    if (!bb_write_byte(&instructions, 0x10) || !bb_write_uleb(&instructions, 0)) {
        bb_free(&imports);
        bb_free(&instructions);
        return 1;
    }
    if (!bb_write_byte(&instructions, 0x0B)) {
        bb_free(&imports);
        bb_free(&instructions);
        return 1;
    }

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    const uint8_t param_types[] = { VALTYPE_I32, VALTYPE_I32 };
    const uint8_t result_types[] = { VALTYPE_I32 };
    ByteBuffer module_bytes = {0};
    if (!build_module_with_locals(&module_bytes,
                                  bodies,
                                  sizes,
                                  NULL,
                                  NULL,
                                  1,
                                  &imports,
                                  NULL,
                                  0,
                                  0,
                                  0,
                                  0,
                                  result_types,
                                  1,
                                  param_types,
                                  2)) {
        bb_free(&imports);
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }
    bb_free(&imports);

    WasmModule* module = load_module_from_bytes(module_bytes.data, module_bytes.size);
    if (!module) {
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }

    fa_Runtime* runtime = fa_Runtime_init();
    if (!runtime) {
        cleanup_job(NULL, NULL, module, &module_bytes, &instructions);
        return 1;
    }
    if (fa_Runtime_attachModule(runtime, module) != FA_RUNTIME_OK) {
        cleanup_job(runtime, NULL, module, &module_bytes, &instructions);
        return 1;
    }
    if (fa_Runtime_bindHostFunction(runtime, "env", "host_add", host_add, NULL) != FA_RUNTIME_OK) {
        cleanup_job(runtime, NULL, module, &module_bytes, &instructions);
        return 1;
    }
    fa_Job* job = fa_Runtime_createJob(runtime);
    if (!job) {
        cleanup_job(runtime, NULL, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 1);
    if (status != FA_RUNTIME_OK) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    const fa_JobValue* value = fa_JobStack_peek(&job->stack, 0);
    if (!value || value->kind != fa_job_value_i32 || value->payload.i32_value != 12) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return 0;
}

static int test_imported_memory_binding(void) {
    ByteBuffer imports = {0};
    if (!bb_write_uleb(&imports, 1)) {
        bb_free(&imports);
        return 1;
    }
    if (!bb_write_string(&imports, "env") || !bb_write_string(&imports, "mem0")) {
        bb_free(&imports);
        return 1;
    }
    if (!bb_write_byte(&imports, 0x02) || !bb_write_uleb(&imports, 0x00) ||
        !bb_write_uleb(&imports, 1)) {
        bb_free(&imports);
        return 1;
    }

    ByteBuffer instructions = {0};
    if (!bb_write_byte(&instructions, 0x41) || !bb_write_sleb32(&instructions, 0)) {
        bb_free(&imports);
        bb_free(&instructions);
        return 1;
    }
    if (!bb_write_byte(&instructions, 0x28) || !bb_write_uleb(&instructions, 0) ||
        !bb_write_uleb(&instructions, 0)) {
        bb_free(&imports);
        bb_free(&instructions);
        return 1;
    }
    if (!bb_write_byte(&instructions, 0x0B)) {
        bb_free(&imports);
        bb_free(&instructions);
        return 1;
    }

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module_with_locals(&module_bytes,
                                  bodies,
                                  sizes,
                                  NULL,
                                  NULL,
                                  1,
                                  &imports,
                                  NULL,
                                  0,
                                  0,
                                  0,
                                  0,
                                  kResultI32,
                                  1,
                                  NULL,
                                  0)) {
        bb_free(&imports);
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }

    WasmModule* module = load_module_from_bytes(module_bytes.data, module_bytes.size);
    if (!module) {
        bb_free(&imports);
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }

    fa_Runtime* runtime = fa_Runtime_init();
    if (!runtime) {
        bb_free(&imports);
        cleanup_job(NULL, NULL, module, &module_bytes, &instructions);
        return 1;
    }

    uint8_t* memory_data = (uint8_t*)calloc(FA_WASM_PAGE_SIZE, 1);
    if (!memory_data) {
        bb_free(&imports);
        cleanup_job(runtime, NULL, module, &module_bytes, &instructions);
        return 1;
    }
    i32 expected = 42;
    memcpy(memory_data, &expected, sizeof(expected));
    fa_RuntimeHostMemory host_memory = {0};
    host_memory.data = memory_data;
    host_memory.size_bytes = FA_WASM_PAGE_SIZE;
    if (fa_Runtime_bindImportedMemory(runtime, "env", "mem0", &host_memory) != FA_RUNTIME_OK) {
        free(memory_data);
        bb_free(&imports);
        cleanup_job(runtime, NULL, module, &module_bytes, &instructions);
        return 1;
    }
    if (fa_Runtime_attachModule(runtime, module) != FA_RUNTIME_OK) {
        free(memory_data);
        bb_free(&imports);
        cleanup_job(runtime, NULL, module, &module_bytes, &instructions);
        return 1;
    }

    fa_Job* job = fa_Runtime_createJob(runtime);
    if (!job) {
        free(memory_data);
        bb_free(&imports);
        cleanup_job(runtime, NULL, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    if (status != FA_RUNTIME_OK) {
        free(memory_data);
        bb_free(&imports);
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    const fa_JobValue* value = fa_JobStack_peek(&job->stack, 0);
    if (!value || value->kind != fa_job_value_i32 || value->payload.i32_value != expected) {
        free(memory_data);
        bb_free(&imports);
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    free(memory_data);
    bb_free(&imports);
    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return 0;
}

static int test_imported_table_binding(void) {
    ByteBuffer imports = {0};
    if (!bb_write_uleb(&imports, 1)) {
        bb_free(&imports);
        return 1;
    }
    if (!bb_write_string(&imports, "env") || !bb_write_string(&imports, "tbl0")) {
        bb_free(&imports);
        return 1;
    }
    if (!bb_write_byte(&imports, 0x01) || !bb_write_byte(&imports, VALTYPE_FUNCREF) ||
        !bb_write_uleb(&imports, 0x00) || !bb_write_uleb(&imports, 3)) {
        bb_free(&imports);
        return 1;
    }

    ByteBuffer instructions = {0};
    if (!bb_write_byte(&instructions, 0xFC) || !bb_write_uleb(&instructions, 16) ||
        !bb_write_uleb(&instructions, 0)) {
        bb_free(&imports);
        bb_free(&instructions);
        return 1;
    }
    if (!bb_write_byte(&instructions, 0x0B)) {
        bb_free(&imports);
        bb_free(&instructions);
        return 1;
    }

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module_with_locals(&module_bytes,
                                  bodies,
                                  sizes,
                                  NULL,
                                  NULL,
                                  1,
                                  &imports,
                                  NULL,
                                  0,
                                  0,
                                  0,
                                  0,
                                  kResultI32,
                                  1,
                                  NULL,
                                  0)) {
        bb_free(&imports);
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }

    WasmModule* module = load_module_from_bytes(module_bytes.data, module_bytes.size);
    if (!module) {
        bb_free(&imports);
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }

    fa_Runtime* runtime = fa_Runtime_init();
    if (!runtime) {
        bb_free(&imports);
        cleanup_job(NULL, NULL, module, &module_bytes, &instructions);
        return 1;
    }

    const uint32_t table_size = 3;
    fa_ptr* table_data = (fa_ptr*)calloc(table_size, sizeof(fa_ptr));
    if (!table_data) {
        bb_free(&imports);
        cleanup_job(runtime, NULL, module, &module_bytes, &instructions);
        return 1;
    }
    fa_RuntimeHostTable host_table = {0};
    host_table.data = table_data;
    host_table.size = table_size;
    if (fa_Runtime_bindImportedTable(runtime, "env", "tbl0", &host_table) != FA_RUNTIME_OK) {
        free(table_data);
        bb_free(&imports);
        cleanup_job(runtime, NULL, module, &module_bytes, &instructions);
        return 1;
    }
    if (fa_Runtime_attachModule(runtime, module) != FA_RUNTIME_OK) {
        free(table_data);
        bb_free(&imports);
        cleanup_job(runtime, NULL, module, &module_bytes, &instructions);
        return 1;
    }

    fa_Job* job = fa_Runtime_createJob(runtime);
    if (!job) {
        free(table_data);
        bb_free(&imports);
        cleanup_job(runtime, NULL, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    if (status != FA_RUNTIME_OK) {
        free(table_data);
        bb_free(&imports);
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    const fa_JobValue* value = fa_JobStack_peek(&job->stack, 0);
    if (!value || value->kind != fa_job_value_i32 || value->payload.i32_value != (i32)table_size) {
        free(table_data);
        bb_free(&imports);
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    free(table_data);
    bb_free(&imports);
    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return 0;
}

static int test_imported_memory_rebind_after_attach(void) {
    ByteBuffer imports = {0};
    if (!bb_write_uleb(&imports, 1)) {
        bb_free(&imports);
        return 1;
    }
    if (!bb_write_string(&imports, "env") || !bb_write_string(&imports, "mem0")) {
        bb_free(&imports);
        return 1;
    }
    if (!bb_write_byte(&imports, 0x02) || !bb_write_uleb(&imports, 0x00) ||
        !bb_write_uleb(&imports, 1)) {
        bb_free(&imports);
        return 1;
    }

    ByteBuffer instructions = {0};
    if (!bb_write_byte(&instructions, 0x41) || !bb_write_sleb32(&instructions, 0)) {
        bb_free(&imports);
        bb_free(&instructions);
        return 1;
    }
    if (!bb_write_byte(&instructions, 0x28) || !bb_write_uleb(&instructions, 0) ||
        !bb_write_uleb(&instructions, 0)) {
        bb_free(&imports);
        bb_free(&instructions);
        return 1;
    }
    if (!bb_write_byte(&instructions, 0x0B)) {
        bb_free(&imports);
        bb_free(&instructions);
        return 1;
    }

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module_with_locals(&module_bytes,
                                  bodies,
                                  sizes,
                                  NULL,
                                  NULL,
                                  1,
                                  &imports,
                                  NULL,
                                  0,
                                  0,
                                  0,
                                  0,
                                  kResultI32,
                                  1,
                                  NULL,
                                  0)) {
        bb_free(&imports);
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }

    WasmModule* module = load_module_from_bytes(module_bytes.data, module_bytes.size);
    if (!module) {
        bb_free(&imports);
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }

    fa_Runtime* runtime = fa_Runtime_init();
    if (!runtime) {
        bb_free(&imports);
        cleanup_job(NULL, NULL, module, &module_bytes, &instructions);
        return 1;
    }

    uint8_t* memory_data_a = (uint8_t*)calloc(FA_WASM_PAGE_SIZE, 1);
    uint8_t* memory_data_b = (uint8_t*)calloc(FA_WASM_PAGE_SIZE, 1);
    if (!memory_data_a || !memory_data_b) {
        free(memory_data_a);
        free(memory_data_b);
        bb_free(&imports);
        cleanup_job(runtime, NULL, module, &module_bytes, &instructions);
        return 1;
    }
    i32 expected_a = 42;
    i32 expected_b = 99;
    memcpy(memory_data_a, &expected_a, sizeof(expected_a));
    memcpy(memory_data_b, &expected_b, sizeof(expected_b));

    fa_RuntimeHostMemory host_memory = {0};
    host_memory.data = memory_data_a;
    host_memory.size_bytes = FA_WASM_PAGE_SIZE;
    if (fa_Runtime_bindImportedMemory(runtime, "env", "mem0", &host_memory) != FA_RUNTIME_OK) {
        free(memory_data_a);
        free(memory_data_b);
        bb_free(&imports);
        cleanup_job(runtime, NULL, module, &module_bytes, &instructions);
        return 1;
    }
    if (fa_Runtime_attachModule(runtime, module) != FA_RUNTIME_OK) {
        free(memory_data_a);
        free(memory_data_b);
        bb_free(&imports);
        cleanup_job(runtime, NULL, module, &module_bytes, &instructions);
        return 1;
    }

    fa_Job* job = fa_Runtime_createJob(runtime);
    if (!job) {
        free(memory_data_a);
        free(memory_data_b);
        bb_free(&imports);
        cleanup_job(runtime, NULL, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    if (status != FA_RUNTIME_OK) {
        free(memory_data_a);
        free(memory_data_b);
        bb_free(&imports);
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    const fa_JobValue* value = fa_JobStack_peek(&job->stack, 0);
    if (!value || value->kind != fa_job_value_i32 || value->payload.i32_value != expected_a) {
        free(memory_data_a);
        free(memory_data_b);
        bb_free(&imports);
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    fa_RuntimeHostMemory invalid_memory = {0};
    invalid_memory.data = memory_data_b;
    invalid_memory.size_bytes = 0;
    if (fa_Runtime_bindImportedMemory(runtime, "env", "mem0", &invalid_memory) != FA_RUNTIME_ERR_TRAP) {
        free(memory_data_a);
        free(memory_data_b);
        bb_free(&imports);
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    if (!runtime->memories || runtime->memories_count == 0 || runtime->memories[0].data != memory_data_a) {
        free(memory_data_a);
        free(memory_data_b);
        bb_free(&imports);
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    host_memory.data = memory_data_b;
    host_memory.size_bytes = FA_WASM_PAGE_SIZE;
    if (fa_Runtime_bindImportedMemory(runtime, "env", "mem0", &host_memory) != FA_RUNTIME_OK) {
        free(memory_data_a);
        free(memory_data_b);
        bb_free(&imports);
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    if (!runtime->memories || runtime->memories_count == 0 ||
        runtime->memories[0].data != memory_data_b ||
        runtime->memories[0].size_bytes != FA_WASM_PAGE_SIZE) {
        free(memory_data_a);
        free(memory_data_b);
        bb_free(&imports);
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    status = fa_Runtime_executeJob(runtime, job, 0);
    if (status != FA_RUNTIME_OK) {
        free(memory_data_a);
        free(memory_data_b);
        bb_free(&imports);
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    value = fa_JobStack_peek(&job->stack, 0);
    if (!value || value->kind != fa_job_value_i32 || value->payload.i32_value != expected_b) {
        free(memory_data_a);
        free(memory_data_b);
        bb_free(&imports);
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    free(memory_data_a);
    free(memory_data_b);
    bb_free(&imports);
    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return 0;
}

static int test_imported_table_rebind_after_attach(void) {
    ByteBuffer imports = {0};
    if (!bb_write_uleb(&imports, 1)) {
        bb_free(&imports);
        return 1;
    }
    if (!bb_write_string(&imports, "env") || !bb_write_string(&imports, "tbl0")) {
        bb_free(&imports);
        return 1;
    }
    if (!bb_write_byte(&imports, 0x01) || !bb_write_byte(&imports, VALTYPE_FUNCREF) ||
        !bb_write_uleb(&imports, 0x00) || !bb_write_uleb(&imports, 3)) {
        bb_free(&imports);
        return 1;
    }

    ByteBuffer instructions = {0};
    if (!bb_write_byte(&instructions, 0xFC) || !bb_write_uleb(&instructions, 16) ||
        !bb_write_uleb(&instructions, 0)) {
        bb_free(&imports);
        bb_free(&instructions);
        return 1;
    }
    if (!bb_write_byte(&instructions, 0x0B)) {
        bb_free(&imports);
        bb_free(&instructions);
        return 1;
    }

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module_with_locals(&module_bytes,
                                  bodies,
                                  sizes,
                                  NULL,
                                  NULL,
                                  1,
                                  &imports,
                                  NULL,
                                  0,
                                  0,
                                  0,
                                  0,
                                  kResultI32,
                                  1,
                                  NULL,
                                  0)) {
        bb_free(&imports);
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }

    WasmModule* module = load_module_from_bytes(module_bytes.data, module_bytes.size);
    if (!module) {
        bb_free(&imports);
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }

    fa_Runtime* runtime = fa_Runtime_init();
    if (!runtime) {
        bb_free(&imports);
        cleanup_job(NULL, NULL, module, &module_bytes, &instructions);
        return 1;
    }

    const uint32_t table_size_a = 3;
    const uint32_t table_size_b = 5;
    fa_ptr* table_data_a = (fa_ptr*)calloc(table_size_a, sizeof(fa_ptr));
    fa_ptr* table_data_b = (fa_ptr*)calloc(table_size_b, sizeof(fa_ptr));
    if (!table_data_a || !table_data_b) {
        free(table_data_a);
        free(table_data_b);
        bb_free(&imports);
        cleanup_job(runtime, NULL, module, &module_bytes, &instructions);
        return 1;
    }

    fa_RuntimeHostTable host_table = {0};
    host_table.data = table_data_a;
    host_table.size = table_size_a;
    if (fa_Runtime_bindImportedTable(runtime, "env", "tbl0", &host_table) != FA_RUNTIME_OK) {
        free(table_data_a);
        free(table_data_b);
        bb_free(&imports);
        cleanup_job(runtime, NULL, module, &module_bytes, &instructions);
        return 1;
    }
    if (fa_Runtime_attachModule(runtime, module) != FA_RUNTIME_OK) {
        free(table_data_a);
        free(table_data_b);
        bb_free(&imports);
        cleanup_job(runtime, NULL, module, &module_bytes, &instructions);
        return 1;
    }

    fa_Job* job = fa_Runtime_createJob(runtime);
    if (!job) {
        free(table_data_a);
        free(table_data_b);
        bb_free(&imports);
        cleanup_job(runtime, NULL, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    if (status != FA_RUNTIME_OK) {
        free(table_data_a);
        free(table_data_b);
        bb_free(&imports);
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    const fa_JobValue* value = fa_JobStack_peek(&job->stack, 0);
    if (!value || value->kind != fa_job_value_i32 || value->payload.i32_value != (i32)table_size_a) {
        free(table_data_a);
        free(table_data_b);
        bb_free(&imports);
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    fa_RuntimeHostTable invalid_table = {0};
    invalid_table.data = table_data_b;
    invalid_table.size = 2;
    if (fa_Runtime_bindImportedTable(runtime, "env", "tbl0", &invalid_table) != FA_RUNTIME_ERR_TRAP) {
        free(table_data_a);
        free(table_data_b);
        bb_free(&imports);
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    if (!runtime->tables || runtime->tables_count == 0 || runtime->tables[0].data != table_data_a) {
        free(table_data_a);
        free(table_data_b);
        bb_free(&imports);
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    host_table.data = table_data_b;
    host_table.size = table_size_b;
    if (fa_Runtime_bindImportedTable(runtime, "env", "tbl0", &host_table) != FA_RUNTIME_OK) {
        free(table_data_a);
        free(table_data_b);
        bb_free(&imports);
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    if (!runtime->tables || runtime->tables_count == 0 ||
        runtime->tables[0].data != table_data_b ||
        runtime->tables[0].size != table_size_b) {
        free(table_data_a);
        free(table_data_b);
        bb_free(&imports);
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    status = fa_Runtime_executeJob(runtime, job, 0);
    if (status != FA_RUNTIME_OK) {
        free(table_data_a);
        free(table_data_b);
        bb_free(&imports);
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    value = fa_JobStack_peek(&job->stack, 0);
    if (!value || value->kind != fa_job_value_i32 || value->payload.i32_value != (i32)table_size_b) {
        free(table_data_a);
        free(table_data_b);
        bb_free(&imports);
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    free(table_data_a);
    free(table_data_b);
    bb_free(&imports);
    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return 0;
}

static int test_memory_spill_load_cycles(void) {
    ByteBuffer instructions = {0};
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 0);
    bb_write_byte(&instructions, 0x28);
    bb_write_uleb(&instructions, 0);
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0x0B);

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module(&module_bytes, bodies, sizes, 1, 1, 1, 0, 0, kResultI32, 1, NULL, 0)) {
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    OffloadState state = {0};
    fa_RuntimeSpillHooks hooks = {
        offload_jit_spill_hook,
        offload_jit_load_hook,
        offload_memory_spill_hook,
        offload_memory_load_hook,
        &state
    };
    fa_Runtime_setSpillHooks(runtime, &hooks);

    for (int i = 0; i < 3; ++i) {
        i32 expected = 100 + i;
        if (!runtime->memories || runtime->memories_count == 0 || !runtime->memories[0].data) {
            offload_state_free(&state);
            cleanup_job(runtime, job, module, &module_bytes, &instructions);
            return 1;
        }
        memcpy(runtime->memories[0].data, &expected, sizeof(expected));

        if (fa_Runtime_spillMemory(runtime, 0) != FA_RUNTIME_OK) {
            offload_state_free(&state);
            cleanup_job(runtime, job, module, &module_bytes, &instructions);
            return 1;
        }
        if (runtime->memories[0].data != NULL || !runtime->memories[0].is_spilled) {
            offload_state_free(&state);
            cleanup_job(runtime, job, module, &module_bytes, &instructions);
            return 1;
        }
        if (!execute_expect_i32(runtime, job, 0, expected)) {
            offload_state_free(&state);
            cleanup_job(runtime, job, module, &module_bytes, &instructions);
            return 1;
        }
        if (!runtime->memories[0].data || runtime->memories[0].is_spilled) {
            offload_state_free(&state);
            cleanup_job(runtime, job, module, &module_bytes, &instructions);
            return 1;
        }
    }

    if (state.memory_spill_calls < 3 || state.memory_load_calls < 3) {
        offload_state_free(&state);
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    offload_state_free(&state);
    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return 0;
}

static int test_jit_eviction_trap_reload_cycles(void) {
    test_set_env("FAYASM_MICROCODE", "1");
    if (!fa_ops_microcode_enabled()) {
        return 1;
    }

    const int warmup_pairs = 450;
    ByteBuffer func0 = {0};
    for (int i = 0; i < warmup_pairs; ++i) {
        bb_write_byte(&func0, 0x41);
        bb_write_sleb32(&func0, 0);
        bb_write_byte(&func0, 0x1A);
    }
    bb_write_byte(&func0, 0x41);
    bb_write_sleb32(&func0, 12);
    bb_write_byte(&func0, 0x0B);

    ByteBuffer func1 = {0};
    for (int i = 0; i < warmup_pairs; ++i) {
        bb_write_byte(&func1, 0x41);
        bb_write_sleb32(&func1, 0);
        bb_write_byte(&func1, 0x1A);
    }
    bb_write_byte(&func1, 0x41);
    bb_write_sleb32(&func1, 13);
    bb_write_byte(&func1, 0x0B);

    const uint8_t* bodies[] = { func0.data, func1.data };
    const size_t sizes[] = { func0.size, func1.size };
    ByteBuffer module_bytes = {0};
    if (!build_module(&module_bytes, bodies, sizes, 2, 0, 0, 0, 0, kResultI32, 1, NULL, 0)) {
        bb_free(&func0);
        bb_free(&func1);
        bb_free(&module_bytes);
        return 1;
    }

    WasmModule* module = load_module_from_bytes(module_bytes.data, module_bytes.size);
    if (!module) {
        bb_free(&func0);
        bb_free(&func1);
        bb_free(&module_bytes);
        return 1;
    }

    fa_Runtime* runtime = fa_Runtime_init();
    if (!runtime) {
        wasm_module_free(module);
        bb_free(&func0);
        bb_free(&func1);
        bb_free(&module_bytes);
        return 1;
    }
    runtime->jit_context.config.min_ram_bytes = 0;
    runtime->jit_context.config.min_cpu_count = 1;
    runtime->jit_context.config.min_hot_loop_hits = 0;
    runtime->jit_context.config.min_executed_ops = 1;
    runtime->jit_context.config.min_advantage_score = 0.0f;
    runtime->jit_context.config.max_cache_percent = 0;
    runtime->jit_context.config.max_ops_per_chunk = 0;
    runtime->jit_context.config.max_chunks = 0;

    if (fa_Runtime_attachModule(runtime, module) != FA_RUNTIME_OK) {
        fa_Runtime_free(runtime);
        wasm_module_free(module);
        bb_free(&func0);
        bb_free(&func1);
        bb_free(&module_bytes);
        return 1;
    }

    fa_Job* job = fa_Runtime_createJob(runtime);
    if (!job) {
        fa_Runtime_free(runtime);
        wasm_module_free(module);
        bb_free(&func0);
        bb_free(&func1);
        bb_free(&module_bytes);
        return 1;
    }

    OffloadState state = {0};
    state.trap_target_function = 0;
    fa_RuntimeSpillHooks spill_hooks = {
        offload_jit_spill_hook,
        offload_jit_load_hook,
        offload_memory_spill_hook,
        offload_memory_load_hook,
        &state
    };
    fa_Runtime_setSpillHooks(runtime, &spill_hooks);

    if (!execute_expect_i32(runtime, job, 0, 12)) {
        offload_state_free(&state);
        cleanup_job(runtime, job, module, &module_bytes, &func0);
        bb_free(&func1);
        return 1;
    }
    if (runtime->jit_cache_bytes == 0) {
        offload_state_free(&state);
        cleanup_job(runtime, job, module, &module_bytes, &func0);
        bb_free(&func1);
        return 1;
    }

    if (!execute_expect_i32(runtime, job, 1, 13)) {
        offload_state_free(&state);
        cleanup_job(runtime, job, module, &module_bytes, &func0);
        bb_free(&func1);
        return 1;
    }
    if (state.jit_spill_calls == 0 || !state.jit_blobs[0].opcodes || state.jit_blobs[0].count == 0) {
        offload_state_free(&state);
        cleanup_job(runtime, job, module, &module_bytes, &func0);
        bb_free(&func1);
        return 1;
    }

    fa_RuntimeTrapHooks trap_hooks = { offload_trap_jit_load_handler, &state };
    fa_Runtime_setTrapHooks(runtime, &trap_hooks);
    if (fa_Runtime_setFunctionTrap(runtime, 0, true) != FA_RUNTIME_OK) {
        offload_state_free(&state);
        cleanup_job(runtime, job, module, &module_bytes, &func0);
        bb_free(&func1);
        return 1;
    }

    if (!execute_expect_i32(runtime, job, 0, 12)) {
        offload_state_free(&state);
        cleanup_job(runtime, job, module, &module_bytes, &func0);
        bb_free(&func1);
        return 1;
    }
    const int baseline_spills = state.jit_spill_calls;
    const int baseline_loads = state.jit_load_calls;

    for (int i = 0; i < 3; ++i) {
        if (fa_Runtime_jitSpillProgram(runtime, 0) != FA_RUNTIME_OK) {
            offload_state_free(&state);
            cleanup_job(runtime, job, module, &module_bytes, &func0);
            bb_free(&func1);
            return 1;
        }
        if (!execute_expect_i32(runtime, job, 0, 12)) {
            offload_state_free(&state);
            cleanup_job(runtime, job, module, &module_bytes, &func0);
            bb_free(&func1);
            return 1;
        }
    }

    if (state.trap_calls < 4 ||
        state.jit_spill_calls < baseline_spills + 3 ||
        state.jit_load_calls < baseline_loads + 3) {
        offload_state_free(&state);
        cleanup_job(runtime, job, module, &module_bytes, &func0);
        bb_free(&func1);
        return 1;
    }

    offload_state_free(&state);
    cleanup_job(runtime, job, module, &module_bytes, &func0);
    bb_free(&func1);
    return 0;
}

/* Validates offload of grown memory: memory.grow extends the page set, then a
 * repeated spill/load cycle (driven through the explicit fa_Runtime_loadMemory
 * API) must preserve the full grown region byte-for-byte across iterations.
 * Guards against spill blobs capturing a stale (pre-grow) size on low-RAM
 * targets. */
static int test_memory_grow_spill_load_roundtrip(void) {
    ByteBuffer instructions = {0};
    bb_write_byte(&instructions, 0x41);          /* i32.const 1 (grow delta) */
    bb_write_sleb32(&instructions, 1);
    bb_write_byte(&instructions, 0x40);          /* memory.grow */
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0x1A);          /* drop old size */
    bb_write_byte(&instructions, 0x3F);          /* memory.size -> pages */
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0x0B);

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module(&module_bytes, bodies, sizes, 1, 1, 1, 1, 4, kResultI32, 1, NULL, 0)) {
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    /* Grow from 1 to 2 pages and confirm the runtime tracked the new size. */
    if (!execute_expect_i32(runtime, job, 0, 2)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    const uint64_t grown_bytes = 2ULL * FA_WASM_PAGE_SIZE;
    if (!runtime->memories || runtime->memories_count == 0 ||
        !runtime->memories[0].data ||
        runtime->memories[0].size_bytes != grown_bytes) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    /* Seed the whole grown region (including the second page) with a pattern. */
    for (uint64_t i = 0; i < grown_bytes; ++i) {
        runtime->memories[0].data[i] = (uint8_t)((i * 31u + 7u) & 0xFFu);
    }

    OffloadState state = {0};
    fa_RuntimeSpillHooks hooks = {
        offload_jit_spill_hook,
        offload_jit_load_hook,
        offload_memory_spill_hook,
        offload_memory_load_hook,
        &state
    };
    fa_Runtime_setSpillHooks(runtime, &hooks);

    const int cycles = 5;
    for (int c = 0; c < cycles; ++c) {
        if (fa_Runtime_spillMemory(runtime, 0) != FA_RUNTIME_OK ||
            runtime->memories[0].data != NULL ||
            !runtime->memories[0].is_spilled) {
            offload_state_free(&state);
            cleanup_job(runtime, job, module, &module_bytes, &instructions);
            return 1;
        }
        if (fa_Runtime_loadMemory(runtime, 0) != FA_RUNTIME_OK ||
            !runtime->memories[0].data ||
            runtime->memories[0].is_spilled ||
            runtime->memories[0].size_bytes != grown_bytes) {
            offload_state_free(&state);
            cleanup_job(runtime, job, module, &module_bytes, &instructions);
            return 1;
        }
        for (uint64_t i = 0; i < grown_bytes; ++i) {
            if (runtime->memories[0].data[i] != (uint8_t)((i * 31u + 7u) & 0xFFu)) {
                offload_state_free(&state);
                cleanup_job(runtime, job, module, &module_bytes, &instructions);
                return 1;
            }
        }
    }

    if (state.memory_spill_calls < cycles || state.memory_load_calls < cycles) {
        offload_state_free(&state);
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    offload_state_free(&state);
    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return 0;
}

/* Exercises the versioned linear-memory spill envelope: grow real memory, seed
   it, serialize, validate the self-describing header, scribble over the live
   bytes, restore from the blob, and confirm the post-grow size + every byte
   come back. Also restores the blob into a separate fresh instance (proving the
   blob carries its own size) and rejects corrupted/mismatched blobs. */
static int test_spill_envelope_memory_roundtrip(void) {
    ByteBuffer instructions = {0};
    bb_write_byte(&instructions, 0x41);          /* i32.const 1 (grow delta) */
    bb_write_sleb32(&instructions, 1);
    bb_write_byte(&instructions, 0x40);          /* memory.grow */
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0x1A);          /* drop old size */
    bb_write_byte(&instructions, 0x3F);          /* memory.size -> pages */
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0x0B);

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module(&module_bytes, bodies, sizes, 1, 1, 1, 1, 4, kResultI32, 1, NULL, 0)) {
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    if (!execute_expect_i32(runtime, job, 0, 2)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    const uint64_t grown_bytes = 2ULL * FA_WASM_PAGE_SIZE;
    if (!runtime->memories || runtime->memories[0].size_bytes != grown_bytes ||
        !runtime->memories[0].data) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    for (uint64_t i = 0; i < grown_bytes; ++i) {
        runtime->memories[0].data[i] = (uint8_t)((i * 131u + 17u) & 0xFFu);
    }

    /* Serialize into a versioned blob. */
    size_t needed = fa_Runtime_serializedMemorySize(runtime, 0);
    if (needed != FA_SPILL_HEADER_BYTES + FA_SPILL_MEMORY_BODY_HEADER_BYTES + grown_bytes) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    uint8_t* blob = (uint8_t*)malloc(needed);
    if (!blob) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    size_t written = 0;
    /* Undersized buffer must be rejected. */
    if (fa_Runtime_serializeMemory(runtime, 0, blob, needed - 1, &written) || written != 0) {
        free(blob);
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    if (!fa_Runtime_serializeMemory(runtime, 0, blob, needed, &written) || written != needed) {
        free(blob);
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    /* Self-describing header: envelope + memory sub-header (flags + size). */
    if (fa_spill_get_u32(blob) != FA_SPILL_MAGIC ||
        fa_spill_get_u16(blob + 6) != (uint16_t)FA_SPILL_KIND_MEMORY ||
        fa_spill_get_u64(blob + 8) != FA_SPILL_MEMORY_BODY_HEADER_BYTES + grown_bytes ||
        blob[FA_SPILL_HEADER_BYTES] != 0x00u /* not memory64 */ ||
        fa_spill_get_u64(blob + FA_SPILL_HEADER_BYTES + 8) != grown_bytes) {
        free(blob);
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    /* Corrupt the live memory, then restore it from the blob. */
    memset(runtime->memories[0].data, 0xAB, (size_t)grown_bytes);
    if (!fa_Runtime_deserializeMemory(runtime, 0, blob, written) ||
        runtime->memories[0].size_bytes != grown_bytes ||
        runtime->memories[0].is_spilled ||
        !runtime->memories[0].data) {
        free(blob);
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    for (uint64_t i = 0; i < grown_bytes; ++i) {
        if (runtime->memories[0].data[i] != (uint8_t)((i * 131u + 17u) & 0xFFu)) {
            free(blob);
            cleanup_job(runtime, job, module, &module_bytes, &instructions);
            return 1;
        }
    }

    /* Restore the blob into a separate fresh instance (1-page module): the blob
       carries its own size, so the target ends up with the full grown region. */
    ByteBuffer module_bytes2 = {0};
    if (!build_module(&module_bytes2, bodies, sizes, 1, 1, 1, 1, 4, kResultI32, 1, NULL, 0)) {
        free(blob);
        bb_free(&module_bytes2);
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    fa_Runtime* runtime2 = NULL;
    fa_Job* job2 = NULL;
    WasmModule* module2 = NULL;
    if (!run_job(&module_bytes2, &runtime2, &job2, &module2)) {
        free(blob);
        cleanup_job(runtime2, job2, module2, &module_bytes2, NULL);
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    int cross_ok = (fa_Runtime_deserializeMemory(runtime2, 0, blob, written) &&
                    runtime2->memories[0].size_bytes == grown_bytes &&
                    runtime2->memories[0].data != NULL);
    for (uint64_t i = 0; cross_ok && i < grown_bytes; ++i) {
        if (runtime2->memories[0].data[i] != (uint8_t)((i * 131u + 17u) & 0xFFu)) {
            cross_ok = 0;
        }
    }
    cleanup_job(runtime2, job2, module2, &module_bytes2, NULL);
    if (!cross_ok) {
        free(blob);
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    /* Corruption / mismatch rejection. */
    uint8_t saved_magic = blob[0];
    blob[0] ^= 0xFFu;
    int rejected = !fa_Runtime_deserializeMemory(runtime, 0, blob, written);
    blob[0] = saved_magic;
    if (!rejected) {
        free(blob);
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    /* Wrong kind (claim JIT opcodes) must be rejected. */
    fa_spill_put_u16(blob + 6, (uint16_t)FA_SPILL_KIND_JIT_OPCODES);
    rejected = !fa_Runtime_deserializeMemory(runtime, 0, blob, written);
    fa_spill_put_u16(blob + 6, (uint16_t)FA_SPILL_KIND_MEMORY);
    if (!rejected) {
        free(blob);
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    /* Truncated buffer (drops trailing payload) must be rejected. */
    if (fa_Runtime_deserializeMemory(runtime, 0, blob, written - 1)) {
        free(blob);
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    free(blob);
    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return 0;
}

static int run_wasm_sample_export_i32(const char* sample_name,
                                      const char* test_name,
                                      const char* const* exports,
                                      size_t export_count,
                                      i32 expected);

static int test_wasm_sample_arithmetic(void) {
    const char* exports[] = { "sample_const42", "_sample_const42" };
    return run_wasm_sample_export_i32("arithmetic.wasm",
                                      "test_wasm_sample_arithmetic",
                                      exports,
                                      sizeof(exports) / sizeof(exports[0]),
                                      42);
}

static int test_wasm_sample_arithmetic_mul_add(void) {
    const char* exports[] = { "sample_mul_add_const", "_sample_mul_add_const" };
    return run_wasm_sample_export_i32("arithmetic.wasm",
                                      "test_wasm_sample_arithmetic_mul_add",
                                      exports,
                                      sizeof(exports) / sizeof(exports[0]),
                                      42);
}

static int test_wasm_sample_control_flow(void) {
    const char* exports[] = { "sample_loop_sum", "_sample_loop_sum" };
    return run_wasm_sample_export_i32("control_flow.wasm",
                                      "test_wasm_sample_control_flow",
                                      exports,
                                      sizeof(exports) / sizeof(exports[0]),
                                      55);
}

static int test_wasm_sample_control_flow_factorial(void) {
    const char* exports[] = { "sample_factorial_6", "_sample_factorial_6" };
    return run_wasm_sample_export_i32("control_flow.wasm",
                                      "test_wasm_sample_control_flow_factorial",
                                      exports,
                                      sizeof(exports) / sizeof(exports[0]),
                                      720);
}

static int test_wasm_sample_advanced_memory_mix(void) {
    const char* exports[] = { "sample_memory_mix", "_sample_memory_mix" };
    return run_wasm_sample_export_i32("advanced_runtime.wasm",
                                      "test_wasm_sample_advanced_memory_mix",
                                      exports,
                                      sizeof(exports) / sizeof(exports[0]),
                                      3413);
}

static int test_wasm_sample_advanced_call_chain(void) {
    const char* exports[] = { "sample_call_chain", "_sample_call_chain" };
    return run_wasm_sample_export_i32("advanced_runtime.wasm",
                                      "test_wasm_sample_advanced_call_chain",
                                      exports,
                                      sizeof(exports) / sizeof(exports[0]),
                                      150);
}

static int run_wasm_sample_export_i32(const char* sample_name,
                                      const char* test_name,
                                      const char* const* exports,
                                      size_t export_count,
                                      i32 expected) {
    char path[PATH_MAX] = {0};
    if (!resolve_wasm_sample_path(sample_name, path, sizeof(path))) {
        printf("SKIP: %s (build wasm_samples first)\n", test_name);
        return 0;
    }

    WasmModule* module = load_module_from_path(path, 1);
    if (!module) {
        return 1;
    }
    uint32_t function_index = 0;
    if (!module_find_exported_function(module, exports, export_count, &function_index)) {
        wasm_module_free(module);
        return 1;
    }

    fa_Runtime* runtime = fa_Runtime_init();
    if (!runtime) {
        wasm_module_free(module);
        return 1;
    }
    if (fa_Runtime_attachModule(runtime, module) != FA_RUNTIME_OK) {
        fa_Runtime_free(runtime);
        wasm_module_free(module);
        return 1;
    }
    fa_Job* job = fa_Runtime_createJob(runtime);
    if (!job) {
        fa_Runtime_free(runtime);
        wasm_module_free(module);
        return 1;
    }

    int ok = execute_expect_i32(runtime, job, function_index, expected);
    cleanup_job(runtime, job, module, NULL, NULL);
    return ok ? 0 : 1;
}

/* Builds an i32 argument value for parameterized smoke exports. */
static fa_JobValue sample_arg_i32(i32 v) {
    fa_JobValue value = {0};
    value.kind = fa_job_value_i32;
    value.is_signed = true;
    value.bit_width = 32;
    value.payload.i32_value = v;
    return value;
}

/* Builds an i64 argument value for parameterized smoke exports. */
static fa_JobValue sample_arg_i64(i64 v) {
    fa_JobValue value = {0};
    value.kind = fa_job_value_i64;
    value.is_signed = true;
    value.bit_width = 64;
    value.payload.i64_value = v;
    return value;
}

/* Builds an f32 argument value for parameterized smoke exports. */
static fa_JobValue sample_arg_f32(f32 v) {
    fa_JobValue value = {0};
    value.kind = fa_job_value_f32;
    value.bit_width = 32;
    value.payload.f32_value = v;
    return value;
}

/* Builds an f64 argument value for parameterized smoke exports. */
static fa_JobValue sample_arg_f64(f64 v) {
    fa_JobValue value = {0};
    value.kind = fa_job_value_f64;
    value.bit_width = 64;
    value.payload.f64_value = v;
    return value;
}

/* Loads a sample module and runs an export with typed args, comparing the
 * top-of-stack result against an expected i32/i64 value. Exercises
 * fa_Runtime_executeJobWithArgs and argument transfer with real toolchain
 * output. */
static int run_wasm_sample_export_checked(const char* sample_name,
                                          const char* test_name,
                                          const char* const* exports,
                                          size_t export_count,
                                          const fa_JobValue* args,
                                          uint32_t arg_count,
                                          fa_JobValue expected) {
    char path[PATH_MAX] = {0};
    if (!resolve_wasm_sample_path(sample_name, path, sizeof(path))) {
        printf("SKIP: %s (build wasm_samples first)\n", test_name);
        return 0;
    }

    WasmModule* module = load_module_from_path(path, 1);
    if (!module) {
        return 1;
    }
    uint32_t function_index = 0;
    if (!module_find_exported_function(module, exports, export_count, &function_index)) {
        wasm_module_free(module);
        return 1;
    }

    fa_Runtime* runtime = fa_Runtime_init();
    if (!runtime) {
        wasm_module_free(module);
        return 1;
    }
    if (fa_Runtime_attachModule(runtime, module) != FA_RUNTIME_OK) {
        fa_Runtime_free(runtime);
        wasm_module_free(module);
        return 1;
    }
    fa_Job* job = fa_Runtime_createJob(runtime);
    if (!job) {
        fa_Runtime_free(runtime);
        wasm_module_free(module);
        return 1;
    }

    int status = fa_Runtime_executeJobWithArgs(runtime, job, function_index, args, arg_count);
    int ok = 0;
    if (status == FA_RUNTIME_OK) {
        const fa_JobValue* value = fa_JobStack_peek(&job->stack, 0);
        if (value && value->kind == expected.kind) {
            if (expected.kind == fa_job_value_i32) {
                ok = (value->payload.i32_value == expected.payload.i32_value);
            } else if (expected.kind == fa_job_value_i64) {
                ok = (value->payload.i64_value == expected.payload.i64_value);
            } else if (expected.kind == fa_job_value_f32) {
                /* Tolerant compare: smoke fixtures pick exactly-representable
                 * results, but allow a small epsilon for iterative kernels. */
                ok = (fabsf(value->payload.f32_value - expected.payload.f32_value) <= 1e-4f);
            } else if (expected.kind == fa_job_value_f64) {
                ok = (fabs(value->payload.f64_value - expected.payload.f64_value) <= 1e-9);
            }
        }
    }
    cleanup_job(runtime, job, module, NULL, NULL);
    return ok ? 0 : 1;
}

/* Parameterized i32 export: sample_add_i32(40, 2) == 42 (arg transfer). */
static int test_wasm_sample_typed_add_i32(void) {
    const char* exports[] = { "sample_add_i32", "_sample_add_i32" };
    fa_JobValue args[] = { sample_arg_i32(40), sample_arg_i32(2) };
    return run_wasm_sample_export_checked("typed_values.wasm",
                                          "test_wasm_sample_typed_add_i32",
                                          exports,
                                          sizeof(exports) / sizeof(exports[0]),
                                          args,
                                          (uint32_t)(sizeof(args) / sizeof(args[0])),
                                          sample_arg_i32(42));
}

/* Arg-driven control flow: sample_sum_to_n(100) == 5050. */
static int test_wasm_sample_typed_sum_to_n(void) {
    const char* exports[] = { "sample_sum_to_n", "_sample_sum_to_n" };
    fa_JobValue args[] = { sample_arg_i32(100) };
    return run_wasm_sample_export_checked("typed_values.wasm",
                                          "test_wasm_sample_typed_sum_to_n",
                                          exports,
                                          sizeof(exports) / sizeof(exports[0]),
                                          args,
                                          (uint32_t)(sizeof(args) / sizeof(args[0])),
                                          sample_arg_i32(5050));
}

/* i64 params + i64 return: sample_scale_i64(100000, 100000) == 10000000001. */
static int test_wasm_sample_typed_scale_i64(void) {
    const char* exports[] = { "sample_scale_i64", "_sample_scale_i64" };
    fa_JobValue args[] = { sample_arg_i64(100000), sample_arg_i64(100000) };
    return run_wasm_sample_export_checked("typed_values.wasm",
                                          "test_wasm_sample_typed_scale_i64",
                                          exports,
                                          sizeof(exports) / sizeof(exports[0]),
                                          args,
                                          (uint32_t)(sizeof(args) / sizeof(args[0])),
                                          sample_arg_i64(10000000001LL));
}

/* Runs `f64.const value; (0xFC sub); end` as a one-shot i32-returning function
 * and checks the i32 payload. Exercises the scalar saturating truncation
 * conversions directly with hand-built bytecode. Returns 1 on match. */
static int run_trunc_sat_f64_i32_case(double value, uint8_t sub, i32 expected) {
    ByteBuffer instructions = {0};
    bb_write_byte(&instructions, 0x44);          /* f64.const */
    bb_write_f64(&instructions, value);
    bb_write_byte(&instructions, 0xFC);
    bb_write_uleb(&instructions, sub);
    bb_write_byte(&instructions, 0x0B);          /* end */

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module(&module_bytes, bodies, sizes, 1, 0, 0, 0, 0, kResultI32, 1, NULL, 0)) {
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 0;
    }
    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 0;
    }
    int status = fa_Runtime_executeJob(runtime, job, 0);
    int ok = 0;
    if (status == FA_RUNTIME_OK) {
        const fa_JobValue* top = fa_JobStack_peek(&job->stack, 0);
        ok = (top && top->kind == fa_job_value_i32 && top->payload.i32_value == expected);
    }
    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return ok;
}

/* Saturation edge cases for the i32 trunc_sat conversions (0xFC 0x02 signed,
 * 0xFC 0x03 unsigned): NaN -> 0, +/-inf and overflow clamp to the type bounds,
 * negatives clamp to 0 for the unsigned form. Locks in the runtime handlers
 * that the floating_point smoke fixture only touches on the in-range path. */
/* Trapping truncations at the exact limits, on both execution paths. */
static int test_trunc_trap_boundaries(void) {
    static const struct { uint8_t opcode; double value; int traps; i64 expected; } cases[] = {
        {0xAA, 2147483648.0, 1, 0}, {0xAA, 2147483647.9, 0, INT32_MAX}, {0xAA, -2147483648.9, 0, INT32_MIN},
        {0xAA, -2147483649.0, 1, 0}, {0xAA, NAN, 1, 0}, {0xAA, INFINITY, 1, 0},
        {0xAB, -0.9, 0, 0}, {0xAB, -1.0, 1, 0}, {0xAB, 4294967295.5, 0, -1}, {0xAB, 4294967296.0, 1, 0},
        {0xB0, 9223372036854775808.0, 1, 0}, {0xB0, 9223372036854774784.0, 0, 9223372036854774784LL},
        {0xB0, -9223372036854775808.0, 0, INT64_MIN}, {0xB0, -9223372036854777856.0, 1, 0}, {0xB0, NAN, 1, 0},
        {0xB1, -0.9, 0, 0}, {0xB1, -1.0, 1, 0}, {0xB1, 18446744073709549568.0, 0, -2048},
        {0xB1, 18446744073709551616.0, 1, 0}, {0xB1, -INFINITY, 1, 0},
        /* f32 sources: 2^31, 2^32, 2^63 and 2^64 are exact in single precision */
        {0xA8, 2147483648.0, 1, 0}, {0xA8, 2147483520.0, 0, 2147483520}, {0xA9, -0.5, 0, 0},
        {0xA9, 4294967296.0, 1, 0}, {0xAE, 9223372036854775808.0, 1, 0}, {0xAF, 18446744073709551616.0, 1, 0},
        {0xAF, -0.5, 0, 0}};
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        const uint8_t opcode = cases[i].opcode;
        const int from_f32 = opcode == 0xA8 || opcode == 0xA9 || opcode == 0xAE || opcode == 0xAF;
        const uint8_t types[] = {1, 0x60, 1, from_f32 ? 0x7D : 0x7C, 1, opcode <= 0xAB ? 0x7F : 0x7E};
        const uint8_t code[] = {0x20, 0, opcode, 0x0B};
        const ProgramFunction function = PROGRAM_FN(0, 0, code);
        fa_JobValue arg = from_f32 ? sample_arg_f32((f32)cases[i].value) : sample_arg_f64(cases[i].value);
        Program actual, expected;
        if (!program_open(&actual, types, sizeof(types), &function, 1, NULL, 0, 1)) return 1;
        if (!program_open(&expected, types, sizeof(types), &function, 1, NULL, 0, 0)) { program_close(&actual); return 1; }
        int failed = 0;
        for (int pass = 0; pass < 3 && !failed; ++pass) {
            int status = 0;
            failed = !program_step_matches(&actual, &expected, 0, &arg, 1, &status) ||
                     (status != FA_RUNTIME_OK) != cases[i].traps;
            const fa_JobValue* result = fa_JobStack_peek(&actual.job->stack, 0);
            if (!failed && !cases[i].traps) {
                failed = !result || (opcode <= 0xAB ? (i64)result->payload.i32_value : result->payload.i64_value) != cases[i].expected;
            }
        }
        if (failed) fprintf(stderr, "truncation boundary failed opcode=%02x value=%g\n", opcode, cases[i].value);
        program_close(&actual);
        program_close(&expected);
        if (failed) return 1;
    }
    return 0;
}

static int test_trunc_sat_f64_i32_saturation(void) {
    const double inf = (double)INFINITY;
    const double nan_value = (double)NAN;
    /* i32.trunc_sat_f64_s (0x02). */
    if (!run_trunc_sat_f64_i32_case(3.9, 0x02, 3)) return 1;
    if (!run_trunc_sat_f64_i32_case(-3.9, 0x02, -3)) return 1;
    if (!run_trunc_sat_f64_i32_case(nan_value, 0x02, 0)) return 1;
    if (!run_trunc_sat_f64_i32_case(inf, 0x02, INT32_MAX)) return 1;
    if (!run_trunc_sat_f64_i32_case(-inf, 0x02, INT32_MIN)) return 1;
    if (!run_trunc_sat_f64_i32_case(1e30, 0x02, INT32_MAX)) return 1;
    if (!run_trunc_sat_f64_i32_case(-1e30, 0x02, INT32_MIN)) return 1;
    /* i32.trunc_sat_f64_u (0x03): UINT32_MAX reads back as -1 in i32 payload. */
    if (!run_trunc_sat_f64_i32_case(-1.0, 0x03, 0)) return 1;
    if (!run_trunc_sat_f64_i32_case(nan_value, 0x03, 0)) return 1;
    if (!run_trunc_sat_f64_i32_case(1e30, 0x03, (i32)UINT32_MAX)) return 1;
    if (!run_trunc_sat_f64_i32_case(4294967295.0, 0x03, (i32)UINT32_MAX)) return 1;
    return 0;
}

/* f64 args + f64 return: Horner polynomial 3x^3-2x^2+x-5 at x=2 == 13.0. */
static int test_wasm_sample_float_poly(void) {
    const char* exports[] = { "sample_f64_poly", "_sample_f64_poly" };
    fa_JobValue args[] = { sample_arg_f64(2.0) };
    return run_wasm_sample_export_checked("floating_point.wasm",
                                          "test_wasm_sample_float_poly",
                                          exports,
                                          sizeof(exports) / sizeof(exports[0]),
                                          args,
                                          (uint32_t)(sizeof(args) / sizeof(args[0])),
                                          sample_arg_f64(13.0));
}

/* f64 mul/add + open-coded sqrt loop: hypot(3,4) == 5.0. */
static int test_wasm_sample_float_hypot(void) {
    const char* exports[] = { "sample_f64_hypot", "_sample_f64_hypot" };
    fa_JobValue args[] = { sample_arg_f64(3.0), sample_arg_f64(4.0) };
    return run_wasm_sample_export_checked("floating_point.wasm",
                                          "test_wasm_sample_float_hypot",
                                          exports,
                                          sizeof(exports) / sizeof(exports[0]),
                                          args,
                                          (uint32_t)(sizeof(args) / sizeof(args[0])),
                                          sample_arg_f64(5.0));
}

/* f32 args + f32 return: lerp(0, 10, 0.5) == 5.0f. */
static int test_wasm_sample_float_lerp(void) {
    const char* exports[] = { "sample_f32_lerp", "_sample_f32_lerp" };
    fa_JobValue args[] = { sample_arg_f32(0.0f), sample_arg_f32(10.0f), sample_arg_f32(0.5f) };
    return run_wasm_sample_export_checked("floating_point.wasm",
                                          "test_wasm_sample_float_lerp",
                                          exports,
                                          sizeof(exports) / sizeof(exports[0]),
                                          args,
                                          (uint32_t)(sizeof(args) / sizeof(args[0])),
                                          sample_arg_f32(5.0f));
}

/* f64->i32 saturating conversion (trunc_sat): round(3.7) == 4. Drives the
 * 0xFC 0x02 path that emcc emits for a plain (int) cast of a double. */
static int test_wasm_sample_float_round(void) {
    const char* exports[] = { "sample_f64_round", "_sample_f64_round" };
    fa_JobValue args[] = { sample_arg_f64(3.7) };
    return run_wasm_sample_export_checked("floating_point.wasm",
                                          "test_wasm_sample_float_round",
                                          exports,
                                          sizeof(exports) / sizeof(exports[0]),
                                          args,
                                          (uint32_t)(sizeof(args) / sizeof(args[0])),
                                          sample_arg_i32(4));
}

/* i32->f64 conversion inside a loop: sum(i*1.5, i=1..10) == 82.5. */
static int test_wasm_sample_float_series(void) {
    const char* exports[] = { "sample_f64_series", "_sample_f64_series" };
    fa_JobValue args[] = { sample_arg_i32(10) };
    return run_wasm_sample_export_checked("floating_point.wasm",
                                          "test_wasm_sample_float_series",
                                          exports,
                                          sizeof(exports) / sizeof(exports[0]),
                                          args,
                                          (uint32_t)(sizeof(args) / sizeof(args[0])),
                                          sample_arg_f64(82.5));
}

/* call_indirect through a real funcref table: dispatch(2,6,7) selects mul. */
static int test_wasm_sample_dispatch_mul(void) {
    const char* exports[] = { "sample_dispatch", "_sample_dispatch" };
    fa_JobValue args[] = { sample_arg_i32(2), sample_arg_i32(6), sample_arg_i32(7) };
    return run_wasm_sample_export_checked("indirect_dispatch.wasm",
                                          "test_wasm_sample_dispatch_mul",
                                          exports,
                                          sizeof(exports) / sizeof(exports[0]),
                                          args,
                                          (uint32_t)(sizeof(args) / sizeof(args[0])),
                                          sample_arg_i32(42));
}

/* Repeated call_indirect in a loop: fold every op over (6,7) == 61. */
static int test_wasm_sample_dispatch_fold(void) {
    const char* exports[] = { "sample_dispatch_fold", "_sample_dispatch_fold" };
    fa_JobValue args[] = { sample_arg_i32(6), sample_arg_i32(7) };
    return run_wasm_sample_export_checked("indirect_dispatch.wasm",
                                          "test_wasm_sample_dispatch_fold",
                                          exports,
                                          sizeof(exports) / sizeof(exports[0]),
                                          args,
                                          (uint32_t)(sizeof(args) / sizeof(args[0])),
                                          sample_arg_i32(61));
}

/* Dense switch -> br_table: classify(5) == 320 + 50 + 20 == 390. */
static int test_wasm_sample_classify_brtable(void) {
    const char* exports[] = { "sample_classify", "_sample_classify" };
    fa_JobValue args[] = { sample_arg_i32(5) };
    return run_wasm_sample_export_checked("indirect_dispatch.wasm",
                                          "test_wasm_sample_classify_brtable",
                                          exports,
                                          sizeof(exports) / sizeof(exports[0]),
                                          args,
                                          (uint32_t)(sizeof(args) / sizeof(args[0])),
                                          sample_arg_i32(390));
}

/* br_table default arm: classify(9) falls through to -1. */
static int test_wasm_sample_classify_default(void) {
    const char* exports[] = { "sample_classify", "_sample_classify" };
    fa_JobValue args[] = { sample_arg_i32(9) };
    return run_wasm_sample_export_checked("indirect_dispatch.wasm",
                                          "test_wasm_sample_classify_default",
                                          exports,
                                          sizeof(exports) / sizeof(exports[0]),
                                          args,
                                          (uint32_t)(sizeof(args) / sizeof(args[0])),
                                          sample_arg_i32(-1));
}

/* Zero-arg memory-heavy export: bubble sort + weighted checksum == 204. */
static int test_wasm_sample_sort_checksum(void) {
    const char* exports[] = { "sample_sort_checksum", "_sample_sort_checksum" };
    return run_wasm_sample_export_i32("memory_ops.wasm",
                                      "test_wasm_sample_sort_checksum",
                                      exports,
                                      sizeof(exports) / sizeof(exports[0]),
                                      204);
}

/* memcpy/memset over a runtime length -> memory.copy / memory.fill, then a
 * stable unsigned checksum. pipeline(7, 64) == 1380176480. */
static int test_wasm_sample_buffer_pipeline(void) {
    const char* exports[] = { "sample_buffer_pipeline", "_sample_buffer_pipeline" };
    fa_JobValue args[] = { sample_arg_i32(7), sample_arg_i32(64) };
    return run_wasm_sample_export_checked("memory_ops.wasm",
                                          "test_wasm_sample_buffer_pipeline",
                                          exports,
                                          sizeof(exports) / sizeof(exports[0]),
                                          args,
                                          (uint32_t)(sizeof(args) / sizeof(args[0])),
                                          sample_arg_i32(1380176480));
}

/* Data-segment lookup table read by runtime index: squares[5] == 25. */
static int test_wasm_sample_table_lookup(void) {
    const char* exports[] = { "sample_table_lookup", "_sample_table_lookup" };
    fa_JobValue args[] = { sample_arg_i32(5) };
    return run_wasm_sample_export_checked("memory_ops.wasm",
                                          "test_wasm_sample_table_lookup",
                                          exports,
                                          sizeof(exports) / sizeof(exports[0]),
                                          args,
                                          (uint32_t)(sizeof(args) / sizeof(args[0])),
                                          sample_arg_i32(25));
}

static int test_wasm_sample_signed_divrem(void) {
    const char* exports[] = { "sample_signed_divrem", "_sample_signed_divrem" };
    fa_JobValue args[] = { sample_arg_i32(-100), sample_arg_i32(7) };
    return run_wasm_sample_export_checked("integer_ops.wasm", "test_wasm_sample_signed_divrem", exports,
        sizeof(exports) / sizeof(exports[0]), args, 2, sample_arg_i32(-436));
}

static int test_wasm_sample_i32_bit_mix(void) {
    const char* exports[] = { "sample_i32_bit_mix", "_sample_i32_bit_mix" };
    fa_JobValue args[] = { sample_arg_i32(0x12345678) };
    return run_wasm_sample_export_checked("integer_ops.wasm", "test_wasm_sample_i32_bit_mix", exports,
        sizeof(exports) / sizeof(exports[0]), args, 1, sample_arg_i32(388709386));
}

static int test_wasm_sample_i64_bit_mix(void) {
    const char* exports[] = { "sample_i64_bit_mix", "_sample_i64_bit_mix" };
    fa_JobValue args[] = { sample_arg_i64(0x123456789LL) };
    return run_wasm_sample_export_checked("integer_ops.wasm", "test_wasm_sample_i64_bit_mix", exports,
        sizeof(exports) / sizeof(exports[0]), args, 1, sample_arg_i64(4343721840599439908LL));
}

static int test_wasm_sample_nested_calls(void) {
    const char* exports[] = { "sample_nested_calls", "_sample_nested_calls" };
    fa_JobValue args[] = { sample_arg_i32(1), sample_arg_i32(2), sample_arg_i32(3), sample_arg_i32(4) };
    return run_wasm_sample_export_checked("integer_ops.wasm", "test_wasm_sample_nested_calls", exports,
        sizeof(exports) / sizeof(exports[0]), args, 4, sample_arg_i32(42));
}

/* Expected values for the stats_suite fixture come from a native reference
 * build of wasm_samples/src/stats_suite.c (cc -O2 -ffp-contract=off, so no
 * FMA contraction diverges from wasm f64 semantics); fayasm reproduces them
 * bit-identically under both the emcc and rustc fixture builds, so the 1e-9
 * f64 tolerance in run_wasm_sample_export_checked has plenty of slack. */

/* PRNG mean over 4096 uniform draws; tight f64 accumulate loop. */
static int test_wasm_sample_stats_mean(void) {
    const char* exports[] = { "sample_stats_mean", "_sample_stats_mean" };
    fa_JobValue args[] = { sample_arg_i32(4096) };
    return run_wasm_sample_export_checked("stats_suite.wasm",
                                          "test_wasm_sample_stats_mean",
                                          exports,
                                          sizeof(exports) / sizeof(exports[0]),
                                          args,
                                          (uint32_t)(sizeof(args) / sizeof(args[0])),
                                          sample_arg_f64(0.5032667011837475));
}

/* One-pass Welford variance: dependent f64 div/mul/sub chains. */
static int test_wasm_sample_stats_variance(void) {
    const char* exports[] = { "sample_stats_variance", "_sample_stats_variance" };
    fa_JobValue args[] = { sample_arg_i32(4096) };
    return run_wasm_sample_export_checked("stats_suite.wasm",
                                          "test_wasm_sample_stats_variance",
                                          exports,
                                          sizeof(exports) / sizeof(exports[0]),
                                          args,
                                          (uint32_t)(sizeof(args) / sizeof(args[0])),
                                          sample_arg_f64(0.08247046371009549));
}

/* Least-squares slope of y = 3x + 7 + bounded noise; ~3 for n=2048. */
static int test_wasm_sample_stats_linreg_slope(void) {
    const char* exports[] = { "sample_linreg_slope", "_sample_linreg_slope" };
    fa_JobValue args[] = { sample_arg_i32(2048) };
    return run_wasm_sample_export_checked("stats_suite.wasm",
                                          "test_wasm_sample_stats_linreg_slope",
                                          exports,
                                          sizeof(exports) / sizeof(exports[0]),
                                          args,
                                          (uint32_t)(sizeof(args) / sizeof(args[0])),
                                          sample_arg_f64(3.0000028610236313));
}

/* Pearson correlation with two Newton-sqrt normalizations. */
static int test_wasm_sample_stats_pearson_r(void) {
    const char* exports[] = { "sample_pearson_r", "_sample_pearson_r" };
    fa_JobValue args[] = { sample_arg_i32(4096) };
    return run_wasm_sample_export_checked("stats_suite.wasm",
                                          "test_wasm_sample_stats_pearson_r",
                                          exports,
                                          sizeof(exports) / sizeof(exports[0]),
                                          args,
                                          (uint32_t)(sizeof(args) / sizeof(args[0])),
                                          sample_arg_f64(0.89458235693681454));
}

/* Monte Carlo pi with a fixed seed: hit count is integer-exact. */
static int test_wasm_sample_stats_monte_carlo_pi(void) {
    const char* exports[] = { "sample_monte_carlo_pi", "_sample_monte_carlo_pi" };
    fa_JobValue args[] = { sample_arg_i32(10000), sample_arg_i32(42) };
    return run_wasm_sample_export_checked("stats_suite.wasm",
                                          "test_wasm_sample_stats_monte_carlo_pi",
                                          exports,
                                          sizeof(exports) / sizeof(exports[0]),
                                          args,
                                          (uint32_t)(sizeof(args) / sizeof(args[0])),
                                          sample_arg_f64(3.1551999999999998));
}

/* Sieve of Eratosthenes (memset -> memory.fill): pi(10000) == 1229. */
static int test_wasm_sample_stats_prime_count(void) {
    const char* exports[] = { "sample_prime_count", "_sample_prime_count" };
    fa_JobValue args[] = { sample_arg_i32(10000) };
    return run_wasm_sample_export_checked("stats_suite.wasm",
                                          "test_wasm_sample_stats_prime_count",
                                          exports,
                                          sizeof(exports) / sizeof(exports[0]),
                                          args,
                                          (uint32_t)(sizeof(args) / sizeof(args[0])),
                                          sample_arg_i32(1229));
}

/* 16x16 integer matrix multiply + position-weighted i64 checksum. */
static int test_wasm_sample_stats_matrix_checksum(void) {
    const char* exports[] = { "sample_matrix_checksum", "_sample_matrix_checksum" };
    fa_JobValue args[] = { sample_arg_i32(16) };
    return run_wasm_sample_export_checked("stats_suite.wasm",
                                          "test_wasm_sample_stats_matrix_checksum",
                                          exports,
                                          sizeof(exports) / sizeof(exports[0]),
                                          args,
                                          (uint32_t)(sizeof(args) / sizeof(args[0])),
                                          sample_arg_i64(-39609LL));
}

/* Single-call pipeline combining every stats kernel; locks the whole module. */
static int test_wasm_sample_stats_pipeline(void) {
    const char* exports[] = { "sample_stats_pipeline", "_sample_stats_pipeline" };
    fa_JobValue args[] = { sample_arg_i32(2000) };
    return run_wasm_sample_export_checked("stats_suite.wasm",
                                          "test_wasm_sample_stats_pipeline",
                                          exports,
                                          sizeof(exports) / sizeof(exports[0]),
                                          args,
                                          (uint32_t)(sizeof(args) / sizeof(args[0])),
                                          sample_arg_f64(7.9224987970405749));
}

static int test_wasm_sample_calls_fib(void) {
    const char* exports[] = { "sample_fib", "_sample_fib" };
    fa_JobValue args[] = { sample_arg_i32(15) };
    return run_wasm_sample_export_checked("call_suite.wasm", "test_wasm_sample_calls_fib", exports,
        sizeof(exports) / sizeof(exports[0]), args, 1, sample_arg_i32(610));
}

static int test_wasm_sample_calls_gcd_sum(void) {
    const char* exports[] = { "sample_gcd_sum", "_sample_gcd_sum" };
    fa_JobValue args[] = { sample_arg_i32(360) };
    return run_wasm_sample_export_checked("call_suite.wasm", "test_wasm_sample_calls_gcd_sum", exports,
        sizeof(exports) / sizeof(exports[0]), args, 1, sample_arg_i32(3780));
}

static int test_wasm_sample_calls_quicksort(void) {
    const char* exports[] = { "sample_quicksort_checksum", "_sample_quicksort_checksum" };
    fa_JobValue args[] = { sample_arg_i32(500), sample_arg_i32(7) };
    return run_wasm_sample_export_checked("call_suite.wasm", "test_wasm_sample_calls_quicksort", exports,
        sizeof(exports) / sizeof(exports[0]), args, 2, sample_arg_i32(-795493008));
}

static int test_wasm_sample_calls_dispatch(void) {
    const char* exports[] = { "sample_dispatch_loop", "_sample_dispatch_loop" };
    fa_JobValue args[] = { sample_arg_i32(1000), sample_arg_i32(42) };
    return run_wasm_sample_export_checked("call_suite.wasm", "test_wasm_sample_calls_dispatch", exports,
        sizeof(exports) / sizeof(exports[0]), args, 2, sample_arg_i32(-983950299));
}

static int test_div_by_zero_trap(void) {
    ByteBuffer instructions = {0};
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 4);
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 0);
    bb_write_byte(&instructions, 0x6D);
    bb_write_byte(&instructions, 0x0B);

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module(&module_bytes, bodies, sizes, 1, 0, 0, 0, 0, kResultI32, 1, NULL, 0)) {
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return status == FA_RUNTIME_ERR_TRAP ? 0 : 1;
}

static int test_multi_value_return(void) {
    ByteBuffer instructions = {0};
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 7);
    bb_write_byte(&instructions, 0x42);
    bb_write_sleb32(&instructions, 9);
    bb_write_byte(&instructions, 0x0B);

    const uint8_t result_types[] = { VALTYPE_I32, VALTYPE_I64 };
    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module(&module_bytes, bodies, sizes, 1, 0, 0, 0, 0, result_types, 2, NULL, 0)) {
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    if (status != FA_RUNTIME_OK) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    const fa_JobValue* top = fa_JobStack_peek(&job->stack, 0);
    if (!top || top->kind != fa_job_value_i64 || top->payload.i64_value != 9) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    const fa_JobValue* next = fa_JobStack_peek(&job->stack, 1);
    if (!next || next->kind != fa_job_value_i32 || next->payload.i32_value != 7) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    if (fa_JobStack_peek(&job->stack, 2) != NULL) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return 0;
}

static int test_call_depth_trap(void) {
    ByteBuffer instructions = {0};
    bb_write_byte(&instructions, 0x10);
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0x0B);

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module(&module_bytes, bodies, sizes, 1, 0, 0, 0, 0, NULL, 0, NULL, 0)) {
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    runtime->max_call_depth = 4;

    int status = fa_Runtime_executeJob(runtime, job, 0);
    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return status == FA_RUNTIME_ERR_CALL_DEPTH_EXCEEDED ? 0 : 1;
}

static int test_function_trap_allow(void) {
    ByteBuffer instructions = {0};
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 7);
    bb_write_byte(&instructions, 0x0B);

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module(&module_bytes, bodies, sizes, 1, 0, 0, 0, 0, kResultI32, 1, NULL, 0)) {
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    TrapState state = {0};
    state.status = FA_RUNTIME_OK;
    fa_RuntimeTrapHooks hooks = { trap_handler, &state };
    fa_Runtime_setTrapHooks(runtime, &hooks);
    if (fa_Runtime_setFunctionTrap(runtime, 0, true) != FA_RUNTIME_OK) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    if (status != FA_RUNTIME_OK || state.calls != 1) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    const fa_JobValue* value = fa_JobStack_peek(&job->stack, 0);
    if (!value || value->kind != fa_job_value_i32 || value->payload.i32_value != 7) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return 0;
}

static int test_function_trap_block(void) {
    ByteBuffer instructions = {0};
    bb_write_byte(&instructions, 0x01);
    bb_write_byte(&instructions, 0x0B);

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module(&module_bytes, bodies, sizes, 1, 0, 0, 0, 0, NULL, 0, NULL, 0)) {
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    TrapState state = {0};
    state.status = FA_RUNTIME_ERR_TRAP;
    fa_RuntimeTrapHooks hooks = { trap_handler, &state };
    fa_Runtime_setTrapHooks(runtime, &hooks);
    if (fa_Runtime_setFunctionTrap(runtime, 0, true) != FA_RUNTIME_OK) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    if (status != FA_RUNTIME_ERR_TRAP || state.calls != 1) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return 0;
}

static int test_memory_oob_trap(void) {
    ByteBuffer instructions = {0};
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 65536);
    bb_write_byte(&instructions, 0x28);
    bb_write_uleb(&instructions, 0);
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0x0B);

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module(&module_bytes, bodies, sizes, 1, 1, 1, 0, 0, kResultI32, 1, NULL, 0)) {
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return status == FA_RUNTIME_ERR_TRAP ? 0 : 1;
}

static int test_memory_grow_failure(void) {
    ByteBuffer locals = {0};
    bb_write_uleb(&locals, 1);
    bb_write_uleb(&locals, 2);
    bb_write_byte(&locals, VALTYPE_I32);

    ByteBuffer instructions = {0};
    bb_write_byte(&instructions, 0x3F);
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0x21);
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 1);
    bb_write_byte(&instructions, 0x40);
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0x21);
    bb_write_uleb(&instructions, 1);
    bb_write_byte(&instructions, 0x3F);
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0x20);
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0x6B);
    bb_write_byte(&instructions, 0x20);
    bb_write_uleb(&instructions, 1);
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 1);
    bb_write_byte(&instructions, 0x6A);
    bb_write_byte(&instructions, 0x6A);
    bb_write_byte(&instructions, 0x0B);

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    const uint8_t* locals_list[] = { locals.data };
    const size_t locals_sizes[] = { locals.size };
    ByteBuffer module_bytes = {0};
    if (!build_module_with_locals(&module_bytes,
                                  bodies,
                                  sizes,
                                  locals_list,
                                  locals_sizes,
                                  1,
                                  NULL,
                                  NULL,
                                  1,
                                  1,
                                  1,
                                  1,
                                  kResultI32,
                                  1,
                                  NULL,
                                  0)) {
        bb_free(&locals);
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }
    bb_free(&locals);

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    if (status != FA_RUNTIME_OK) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    const fa_JobValue* top = fa_JobStack_peek(&job->stack, 0);
    if (!top || top->kind != fa_job_value_i32 || top->payload.i32_value != 0) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    if (fa_JobStack_peek(&job->stack, 1) != NULL) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return 0;
}

static int test_memory64_grow_size(void) {
    ByteBuffer memory_payload = {0};
    bb_write_uleb(&memory_payload, 1);
    bb_write_byte(&memory_payload, 0x05);
    bb_write_uleb64(&memory_payload, 1);
    bb_write_uleb64(&memory_payload, 2);

    ByteBuffer instructions = {0};
    bb_write_byte(&instructions, 0x42);
    bb_write_sleb32(&instructions, 1);
    bb_write_byte(&instructions, 0x40);
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0x3F);
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0x0B);

    const uint8_t result_types[] = { VALTYPE_I64, VALTYPE_I64 };
    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module_with_custom_memory(&module_bytes, bodies, sizes, 1, &memory_payload, result_types, 2, NULL, 0)) {
        bb_free(&memory_payload);
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }
    bb_free(&memory_payload);

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    if (status != FA_RUNTIME_OK) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    const fa_JobValue* size = fa_JobStack_peek(&job->stack, 0);
    if (!size || size->kind != fa_job_value_i64 || size->payload.i64_value != 2) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    const fa_JobValue* prev = fa_JobStack_peek(&job->stack, 1);
    if (!prev || prev->kind != fa_job_value_i64 || prev->payload.i64_value != 1) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    if (fa_JobStack_peek(&job->stack, 2) != NULL) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return 0;
}

static int test_multi_memory_memarg(void) {
    ByteBuffer memory_payload = {0};
    bb_write_uleb(&memory_payload, 2);
    bb_write_byte(&memory_payload, 0x00);
    bb_write_uleb(&memory_payload, 1);
    bb_write_byte(&memory_payload, 0x00);
    bb_write_uleb(&memory_payload, 1);

    ByteBuffer instructions = {0};
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 0);
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 42);
    bb_write_byte(&instructions, 0x36);
    bb_write_uleb(&instructions, 1);
    bb_write_uleb(&instructions, 0);
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 0);
    bb_write_byte(&instructions, 0x28);
    bb_write_uleb(&instructions, 1);
    bb_write_uleb(&instructions, 0);
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0x0B);

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module_with_custom_memory(&module_bytes, bodies, sizes, 1, &memory_payload, kResultI32, 1, NULL, 0)) {
        bb_free(&memory_payload);
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }
    bb_free(&memory_payload);

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    if (status != FA_RUNTIME_OK) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    const fa_JobValue* value = fa_JobStack_peek(&job->stack, 0);
    if (!value || value->kind != fa_job_value_i32 || value->payload.i32_value != 42) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    if (fa_JobStack_peek(&job->stack, 1) != NULL) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return 0;
}

static int test_bulk_memory_copy_fill(void) {
    ByteBuffer instructions = {0};
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 0);
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 0x11);
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 4);
    bb_write_byte(&instructions, 0xFC);
    bb_write_uleb(&instructions, 11);
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 8);
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 0);
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 4);
    bb_write_byte(&instructions, 0xFC);
    bb_write_uleb(&instructions, 10);
    bb_write_uleb(&instructions, 0);
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 8);
    bb_write_byte(&instructions, 0x28);
    bb_write_uleb(&instructions, 0);
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0x0B);

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module(&module_bytes, bodies, sizes, 1, 1, 1, 0, 0, kResultI32, 1, NULL, 0)) {
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    if (status != FA_RUNTIME_OK) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    const fa_JobValue* value = fa_JobStack_peek(&job->stack, 0);
    if (!value || value->kind != fa_job_value_i32 || value->payload.i32_value != 0x11111111) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    if (fa_JobStack_peek(&job->stack, 1) != NULL) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return 0;
}

static int test_data_segment_init(void) {
    ByteBuffer memory_payload = {0};
    bb_write_uleb(&memory_payload, 1);
    bb_write_byte(&memory_payload, 0x00);
    bb_write_uleb(&memory_payload, 1);

    ByteBuffer data_payload = {0};
    bb_write_uleb(&data_payload, 1);
    bb_write_uleb(&data_payload, 1);
    bb_write_uleb(&data_payload, 4);
    bb_write_byte(&data_payload, 5);
    bb_write_byte(&data_payload, 0);
    bb_write_byte(&data_payload, 0);
    bb_write_byte(&data_payload, 0);

    ByteBuffer instructions = {0};
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 0);
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 0);
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 4);
    bb_write_byte(&instructions, 0xFC);
    bb_write_uleb(&instructions, 8);
    bb_write_uleb(&instructions, 0);
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 0);
    bb_write_byte(&instructions, 0x28);
    bb_write_uleb(&instructions, 0);
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0x0B);

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module_with_sections(&module_bytes,
                                    bodies,
                                    sizes,
                                    1,
                                    NULL,
                                    &memory_payload,
                                    NULL,
                                    &data_payload,
                                    kResultI32,
                                    1,
                                    NULL,
                                    0)) {
        bb_free(&memory_payload);
        bb_free(&data_payload);
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }
    bb_free(&memory_payload);
    bb_free(&data_payload);

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    if (status != FA_RUNTIME_OK) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    const fa_JobValue* value = fa_JobStack_peek(&job->stack, 0);
    if (!value || value->kind != fa_job_value_i32 || value->payload.i32_value != 5) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    if (fa_JobStack_peek(&job->stack, 1) != NULL) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return 0;
}

static int test_data_segment_active(void) {
    ByteBuffer memory_payload = {0};
    bb_write_uleb(&memory_payload, 1);
    bb_write_byte(&memory_payload, 0x00);
    bb_write_uleb(&memory_payload, 1);

    ByteBuffer data_payload = {0};
    bb_write_uleb(&data_payload, 1);
    bb_write_uleb(&data_payload, 0);
    bb_write_byte(&data_payload, 0x41);
    bb_write_sleb32(&data_payload, 0);
    bb_write_byte(&data_payload, 0x0B);
    bb_write_uleb(&data_payload, 4);
    bb_write_byte(&data_payload, 0x2A);
    bb_write_byte(&data_payload, 0);
    bb_write_byte(&data_payload, 0);
    bb_write_byte(&data_payload, 0);

    ByteBuffer instructions = {0};
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 0);
    bb_write_byte(&instructions, 0x28);
    bb_write_uleb(&instructions, 0);
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0x0B);

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module_with_sections(&module_bytes,
                                    bodies,
                                    sizes,
                                    1,
                                    NULL,
                                    &memory_payload,
                                    NULL,
                                    &data_payload,
                                    kResultI32,
                                    1,
                                    NULL,
                                    0)) {
        bb_free(&memory_payload);
        bb_free(&data_payload);
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }
    bb_free(&memory_payload);
    bb_free(&data_payload);

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    if (status != FA_RUNTIME_OK) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    const fa_JobValue* value = fa_JobStack_peek(&job->stack, 0);
    if (!value || value->kind != fa_job_value_i32 || value->payload.i32_value != 42) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    if (fa_JobStack_peek(&job->stack, 1) != NULL) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return 0;
}

static int test_data_drop_trap(void) {
    ByteBuffer memory_payload = {0};
    bb_write_uleb(&memory_payload, 1);
    bb_write_byte(&memory_payload, 0x00);
    bb_write_uleb(&memory_payload, 1);

    ByteBuffer data_payload = {0};
    bb_write_uleb(&data_payload, 1);
    bb_write_uleb(&data_payload, 1);
    bb_write_uleb(&data_payload, 1);
    bb_write_byte(&data_payload, 0x7F);

    ByteBuffer instructions = {0};
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 0);
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 0);
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 1);
    bb_write_byte(&instructions, 0xFC);
    bb_write_uleb(&instructions, 8);
    bb_write_uleb(&instructions, 0);
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0xFC);
    bb_write_uleb(&instructions, 9);
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 0);
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 0);
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 1);
    bb_write_byte(&instructions, 0xFC);
    bb_write_uleb(&instructions, 8);
    bb_write_uleb(&instructions, 0);
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0x0B);

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module_with_sections(&module_bytes,
                                    bodies,
                                    sizes,
                                    1,
                                    NULL,
                                    &memory_payload,
                                    NULL,
                                    &data_payload,
                                    NULL,
                                    0,
                                    NULL,
                                    0)) {
        bb_free(&memory_payload);
        bb_free(&data_payload);
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }
    bb_free(&memory_payload);
    bb_free(&data_payload);

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return status == FA_RUNTIME_ERR_TRAP ? 0 : 1;
}

static int test_table_init_copy(void) {
    ByteBuffer table_payload = {0};
    bb_write_uleb(&table_payload, 1);
    bb_write_byte(&table_payload, VALTYPE_FUNCREF);
    bb_write_uleb(&table_payload, 0);
    bb_write_uleb(&table_payload, 2);

    ByteBuffer elem_payload = {0};
    bb_write_uleb(&elem_payload, 1);
    bb_write_uleb(&elem_payload, 5);
    bb_write_byte(&elem_payload, VALTYPE_FUNCREF);
    bb_write_uleb(&elem_payload, 1);
    bb_write_byte(&elem_payload, 0xD2);
    bb_write_uleb(&elem_payload, 0);
    bb_write_byte(&elem_payload, 0x0B);

    ByteBuffer instructions = {0};
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 0);
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 0);
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 1);
    bb_write_byte(&instructions, 0xFC);
    bb_write_uleb(&instructions, 12);
    bb_write_uleb(&instructions, 0);
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 1);
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 0);
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 1);
    bb_write_byte(&instructions, 0xFC);
    bb_write_uleb(&instructions, 14);
    bb_write_uleb(&instructions, 0);
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 1);
    bb_write_byte(&instructions, 0x25);
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0x0B);

    ByteBuffer dummy = {0};
    bb_write_byte(&dummy, 0x0B);

    const uint8_t* bodies[] = { instructions.data, dummy.data };
    const size_t sizes[] = { instructions.size, dummy.size };
    const uint8_t result_types[] = { VALTYPE_FUNCREF };
    ByteBuffer module_bytes = {0};
    if (!build_module_with_sections(&module_bytes,
                                    bodies,
                                    sizes,
                                    2,
                                    &table_payload,
                                    NULL,
                                    &elem_payload,
                                    NULL,
                                    result_types,
                                    1,
                                    NULL,
                                    0)) {
        bb_free(&table_payload);
        bb_free(&elem_payload);
        bb_free(&dummy);
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }
    bb_free(&table_payload);
    bb_free(&elem_payload);
    bb_free(&dummy);

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    if (status != FA_RUNTIME_OK) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    const fa_JobValue* value = fa_JobStack_peek(&job->stack, 0);
    if (!value || value->kind != fa_job_value_ref || value->payload.ref_value != 1) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    if (fa_JobStack_peek(&job->stack, 1) != NULL) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return 0;
}

static int test_table_fill_size(void) {
    ByteBuffer table_payload = {0};
    bb_write_uleb(&table_payload, 1);
    bb_write_byte(&table_payload, VALTYPE_FUNCREF);
    bb_write_uleb(&table_payload, 0);
    bb_write_uleb(&table_payload, 3);

    ByteBuffer elem_payload = {0};
    bb_write_uleb(&elem_payload, 1);
    bb_write_uleb(&elem_payload, 0);
    bb_write_byte(&elem_payload, 0x41);
    bb_write_sleb32(&elem_payload, 0);
    bb_write_byte(&elem_payload, 0x0B);
    bb_write_uleb(&elem_payload, 1);
    bb_write_uleb(&elem_payload, 0);

    ByteBuffer instructions = {0};
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 1);
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 0);
    bb_write_byte(&instructions, 0x25);
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 2);
    bb_write_byte(&instructions, 0xFC);
    bb_write_uleb(&instructions, 17);
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 2);
    bb_write_byte(&instructions, 0x25);
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0xFC);
    bb_write_uleb(&instructions, 16);
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0x0B);

    ByteBuffer dummy = {0};
    bb_write_byte(&dummy, 0x0B);

    const uint8_t* bodies[] = { instructions.data, dummy.data };
    const size_t sizes[] = { instructions.size, dummy.size };
    const uint8_t result_types[] = { VALTYPE_FUNCREF, VALTYPE_I32 };
    ByteBuffer module_bytes = {0};
    if (!build_module_with_sections(&module_bytes,
                                    bodies,
                                    sizes,
                                    2,
                                    &table_payload,
                                    NULL,
                                    &elem_payload,
                                    NULL,
                                    result_types,
                                    2,
                                    NULL,
                                    0)) {
        bb_free(&table_payload);
        bb_free(&elem_payload);
        bb_free(&dummy);
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }
    bb_free(&table_payload);
    bb_free(&elem_payload);
    bb_free(&dummy);

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    if (status != FA_RUNTIME_OK) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    const fa_JobValue* size_value = fa_JobStack_peek(&job->stack, 0);
    if (!size_value || size_value->kind != fa_job_value_i32 || size_value->payload.i32_value != 3) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    const fa_JobValue* ref_value = fa_JobStack_peek(&job->stack, 1);
    if (!ref_value || ref_value->kind != fa_job_value_ref || ref_value->payload.ref_value != 1) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    if (fa_JobStack_peek(&job->stack, 2) != NULL) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return 0;
}

static int test_externref_table_active_null_elem_expr(void) {
    ByteBuffer table_payload = {0};
    bb_write_uleb(&table_payload, 1);
    bb_write_byte(&table_payload, VALTYPE_EXTERNREF);
    bb_write_uleb(&table_payload, 0);
    bb_write_uleb(&table_payload, 1);

    ByteBuffer elem_payload = {0};
    bb_write_uleb(&elem_payload, 1);
    bb_write_uleb(&elem_payload, 4);
    bb_write_byte(&elem_payload, 0x41);
    bb_write_sleb32(&elem_payload, 0);
    bb_write_byte(&elem_payload, 0x0B);
    bb_write_byte(&elem_payload, VALTYPE_EXTERNREF);
    bb_write_uleb(&elem_payload, 1);
    bb_write_byte(&elem_payload, 0xD0);
    bb_write_byte(&elem_payload, VALTYPE_EXTERNREF);
    bb_write_byte(&elem_payload, 0x0B);

    ByteBuffer instructions = {0};
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 0);
    bb_write_byte(&instructions, 0x25);
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0x0B);

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    const uint8_t result_types[] = { VALTYPE_EXTERNREF };
    ByteBuffer module_bytes = {0};
    if (!build_module_with_sections(&module_bytes,
                                    bodies,
                                    sizes,
                                    1,
                                    &table_payload,
                                    NULL,
                                    &elem_payload,
                                    NULL,
                                    result_types,
                                    1,
                                    NULL,
                                    0)) {
        bb_free(&table_payload);
        bb_free(&elem_payload);
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }
    bb_free(&table_payload);
    bb_free(&elem_payload);

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    if (status != FA_RUNTIME_OK) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    const fa_JobValue* value = fa_JobStack_peek(&job->stack, 0);
    if (!value || value->kind != fa_job_value_ref || value->payload.ref_value != 0) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    if (fa_JobStack_peek(&job->stack, 1) != NULL) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return 0;
}

static int test_table_init_global_get_element_expr(void) {
    ByteBuffer imports = {0};
    if (!bb_write_uleb(&imports, 1) ||
        !bb_write_string(&imports, "env") ||
        !bb_write_string(&imports, "g_ref") ||
        !bb_write_byte(&imports, 0x03) ||
        !bb_write_byte(&imports, VALTYPE_EXTERNREF) ||
        !bb_write_byte(&imports, 0x00)) {
        bb_free(&imports);
        return 1;
    }

    ByteBuffer table_payload = {0};
    bb_write_uleb(&table_payload, 1);
    bb_write_byte(&table_payload, VALTYPE_EXTERNREF);
    bb_write_uleb(&table_payload, 0);
    bb_write_uleb(&table_payload, 1);

    ByteBuffer elem_payload = {0};
    bb_write_uleb(&elem_payload, 1);
    bb_write_uleb(&elem_payload, 5);
    bb_write_byte(&elem_payload, VALTYPE_EXTERNREF);
    bb_write_uleb(&elem_payload, 1);
    bb_write_byte(&elem_payload, 0x23);
    bb_write_uleb(&elem_payload, 0);
    bb_write_byte(&elem_payload, 0x0B);

    ByteBuffer instructions = {0};
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 0);
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 0);
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 1);
    bb_write_byte(&instructions, 0xFC);
    bb_write_uleb(&instructions, 12);
    bb_write_uleb(&instructions, 0);
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 0);
    bb_write_byte(&instructions, 0x25);
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0x0B);

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    const uint8_t result_types[] = { VALTYPE_EXTERNREF };
    ByteBuffer module_bytes = {0};
    if (!build_module_with_locals(&module_bytes,
                                  bodies,
                                  sizes,
                                  NULL,
                                  NULL,
                                  1,
                                  &imports,
                                  NULL,
                                  0,
                                  0,
                                  0,
                                  0,
                                  result_types,
                                  1,
                                  NULL,
                                  0) ||
        !append_section(&module_bytes, SECTION_TABLE, &table_payload) ||
        !append_section(&module_bytes, SECTION_ELEMENT, &elem_payload)) {
        bb_free(&imports);
        bb_free(&table_payload);
        bb_free(&elem_payload);
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }
    bb_free(&imports);
    bb_free(&table_payload);
    bb_free(&elem_payload);

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    fa_JobValue import_value = {0};
    import_value.kind = fa_job_value_ref;
    import_value.bit_width = (uint8_t)(sizeof(fa_ptr) * 8U);
    import_value.is_signed = false;
    import_value.payload.ref_value = (fa_ptr)0x1234U;
    if (fa_Runtime_setImportedGlobal(runtime, 0, &import_value) != FA_RUNTIME_OK) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    if (status != FA_RUNTIME_OK) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    const fa_JobValue* value = fa_JobStack_peek(&job->stack, 0);
    if (!value || value->kind != fa_job_value_ref || value->payload.ref_value != (fa_ptr)0x1234U) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    if (fa_JobStack_peek(&job->stack, 1) != NULL) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return 0;
}

static int test_call_indirect_basic(void) {
    ByteBuffer table_payload = {0};
    bb_write_uleb(&table_payload, 1);
    bb_write_byte(&table_payload, VALTYPE_FUNCREF);
    bb_write_uleb(&table_payload, 0);
    bb_write_uleb(&table_payload, 1);

    ByteBuffer elem_payload = {0};
    bb_write_uleb(&elem_payload, 1);
    bb_write_uleb(&elem_payload, 0);
    bb_write_byte(&elem_payload, 0x41);
    bb_write_sleb32(&elem_payload, 0);
    bb_write_byte(&elem_payload, 0x0B);
    bb_write_uleb(&elem_payload, 1);
    bb_write_uleb(&elem_payload, 1);

    ByteBuffer caller = {0};
    bb_write_byte(&caller, 0x41);
    bb_write_sleb32(&caller, 0);
    bb_write_byte(&caller, 0x11);
    bb_write_uleb(&caller, 0);
    bb_write_uleb(&caller, 0);
    bb_write_byte(&caller, 0x0B);

    ByteBuffer callee = {0};
    bb_write_byte(&callee, 0x41);
    bb_write_sleb32(&callee, 42);
    bb_write_byte(&callee, 0x0B);

    const uint8_t* bodies[] = { caller.data, callee.data };
    const size_t sizes[] = { caller.size, callee.size };
    ByteBuffer module_bytes = {0};
    if (!build_module_with_sections(&module_bytes,
                                    bodies,
                                    sizes,
                                    2,
                                    &table_payload,
                                    NULL,
                                    &elem_payload,
                                    NULL,
                                    kResultI32,
                                    1,
                                    NULL,
                                    0)) {
        bb_free(&table_payload);
        bb_free(&elem_payload);
        bb_free(&caller);
        bb_free(&callee);
        cleanup_job(NULL, NULL, NULL, &module_bytes, NULL);
        return 1;
    }
    bb_free(&table_payload);
    bb_free(&elem_payload);
    bb_free(&caller);
    bb_free(&callee);

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, NULL);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    if (status != FA_RUNTIME_OK) {
        cleanup_job(runtime, job, module, &module_bytes, NULL);
        return 1;
    }

    const fa_JobValue* value = fa_JobStack_peek(&job->stack, 0);
    if (!value || value->kind != fa_job_value_i32 || value->payload.i32_value != 42) {
        cleanup_job(runtime, job, module, &module_bytes, NULL);
        return 1;
    }
    if (fa_JobStack_peek(&job->stack, 1) != NULL) {
        cleanup_job(runtime, job, module, &module_bytes, NULL);
        return 1;
    }

    cleanup_job(runtime, job, module, &module_bytes, NULL);
    return 0;
}

static int test_call_indirect_function_zero(void) {
    ByteBuffer table_payload = {0};
    bb_write_uleb(&table_payload, 1);
    bb_write_byte(&table_payload, VALTYPE_FUNCREF);
    bb_write_uleb(&table_payload, 0);
    bb_write_uleb(&table_payload, 1);

    ByteBuffer elem_payload = {0};
    bb_write_uleb(&elem_payload, 1);
    bb_write_uleb(&elem_payload, 0);
    bb_write_byte(&elem_payload, 0x41);
    bb_write_sleb32(&elem_payload, 0);
    bb_write_byte(&elem_payload, 0x0B);
    bb_write_uleb(&elem_payload, 1);
    bb_write_uleb(&elem_payload, 0);

    ByteBuffer callee = {0};
    bb_write_byte(&callee, 0x41);
    bb_write_sleb32(&callee, 77);
    bb_write_byte(&callee, 0x0B);

    ByteBuffer caller = {0};
    bb_write_byte(&caller, 0x41);
    bb_write_sleb32(&caller, 0);
    bb_write_byte(&caller, 0x11);
    bb_write_uleb(&caller, 0);
    bb_write_uleb(&caller, 0);
    bb_write_byte(&caller, 0x0B);

    const uint8_t* bodies[] = { callee.data, caller.data };
    const size_t sizes[] = { callee.size, caller.size };
    ByteBuffer module_bytes = {0};
    if (!build_module_with_sections(&module_bytes,
                                    bodies,
                                    sizes,
                                    2,
                                    &table_payload,
                                    NULL,
                                    &elem_payload,
                                    NULL,
                                    kResultI32,
                                    1,
                                    NULL,
                                    0)) {
        bb_free(&table_payload);
        bb_free(&elem_payload);
        bb_free(&callee);
        bb_free(&caller);
        cleanup_job(NULL, NULL, NULL, &module_bytes, NULL);
        return 1;
    }
    bb_free(&table_payload);
    bb_free(&elem_payload);
    bb_free(&callee);
    bb_free(&caller);

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, NULL);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 1);
    if (status != FA_RUNTIME_OK) {
        cleanup_job(runtime, job, module, &module_bytes, NULL);
        return 1;
    }

    const fa_JobValue* value = fa_JobStack_peek(&job->stack, 0);
    if (!value || value->kind != fa_job_value_i32 || value->payload.i32_value != 77) {
        cleanup_job(runtime, job, module, &module_bytes, NULL);
        return 1;
    }
    if (fa_JobStack_peek(&job->stack, 1) != NULL) {
        cleanup_job(runtime, job, module, &module_bytes, NULL);
        return 1;
    }

    cleanup_job(runtime, job, module, &module_bytes, NULL);
    return 0;
}

static int test_call_indirect_null_trap(void) {
    ByteBuffer table_payload = {0};
    bb_write_uleb(&table_payload, 1);
    bb_write_byte(&table_payload, VALTYPE_FUNCREF);
    bb_write_uleb(&table_payload, 0);
    bb_write_uleb(&table_payload, 1);

    ByteBuffer caller = {0};
    bb_write_byte(&caller, 0x41);
    bb_write_sleb32(&caller, 0);
    bb_write_byte(&caller, 0x11);
    bb_write_uleb(&caller, 0);
    bb_write_uleb(&caller, 0);
    bb_write_byte(&caller, 0x0B);

    ByteBuffer callee = {0};
    bb_write_byte(&callee, 0x41);
    bb_write_sleb32(&callee, 7);
    bb_write_byte(&callee, 0x0B);

    const uint8_t* bodies[] = { caller.data, callee.data };
    const size_t sizes[] = { caller.size, callee.size };
    ByteBuffer module_bytes = {0};
    if (!build_module_with_sections(&module_bytes,
                                    bodies,
                                    sizes,
                                    2,
                                    &table_payload,
                                    NULL,
                                    NULL,
                                    NULL,
                                    kResultI32,
                                    1,
                                    NULL,
                                    0)) {
        bb_free(&table_payload);
        bb_free(&caller);
        bb_free(&callee);
        cleanup_job(NULL, NULL, NULL, &module_bytes, NULL);
        return 1;
    }
    bb_free(&table_payload);
    bb_free(&caller);
    bb_free(&callee);

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, NULL);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    cleanup_job(runtime, job, module, &module_bytes, NULL);
    return status == FA_RUNTIME_ERR_TRAP ? 0 : 1;
}

static int test_call_indirect_type_mismatch_trap(void) {
    ByteBuffer module_bytes = {0};
    const uint8_t header[] = {0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00};
    if (!bb_write_bytes(&module_bytes, header, sizeof(header))) {
        bb_free(&module_bytes);
        return 1;
    }

    ByteBuffer payload = {0};

    // Type section: type0 () -> i32, type1 () -> i64.
    bb_write_uleb(&payload, 2);
    bb_write_byte(&payload, 0x60);
    bb_write_uleb(&payload, 0);
    bb_write_uleb(&payload, 1);
    bb_write_byte(&payload, VALTYPE_I32);
    bb_write_byte(&payload, 0x60);
    bb_write_uleb(&payload, 0);
    bb_write_uleb(&payload, 1);
    bb_write_byte(&payload, VALTYPE_I64);
    if (!append_section(&module_bytes, SECTION_TYPE, &payload)) {
        bb_free(&payload);
        bb_free(&module_bytes);
        return 1;
    }

    // Function section: caller uses type0, callee uses type1.
    bb_reset(&payload);
    bb_write_uleb(&payload, 2);
    bb_write_uleb(&payload, 0);
    bb_write_uleb(&payload, 1);
    if (!append_section(&module_bytes, SECTION_FUNCTION, &payload)) {
        bb_free(&payload);
        bb_free(&module_bytes);
        return 1;
    }

    // Table section.
    bb_reset(&payload);
    bb_write_uleb(&payload, 1);
    bb_write_byte(&payload, VALTYPE_FUNCREF);
    bb_write_uleb(&payload, 0);
    bb_write_uleb(&payload, 1);
    if (!append_section(&module_bytes, SECTION_TABLE, &payload)) {
        bb_free(&payload);
        bb_free(&module_bytes);
        return 1;
    }

    // Element section: table[0] = function 1 (type1).
    bb_reset(&payload);
    bb_write_uleb(&payload, 1);
    bb_write_uleb(&payload, 0);
    bb_write_byte(&payload, 0x41);
    bb_write_sleb32(&payload, 0);
    bb_write_byte(&payload, 0x0B);
    bb_write_uleb(&payload, 1);
    bb_write_uleb(&payload, 1);
    if (!append_section(&module_bytes, SECTION_ELEMENT, &payload)) {
        bb_free(&payload);
        bb_free(&module_bytes);
        return 1;
    }

    // Code section.
    ByteBuffer caller = {0};
    bb_write_byte(&caller, 0x41);
    bb_write_sleb32(&caller, 0);
    bb_write_byte(&caller, 0x11);
    bb_write_uleb(&caller, 0);
    bb_write_uleb(&caller, 0);
    bb_write_byte(&caller, 0x0B);

    ByteBuffer callee = {0};
    bb_write_byte(&callee, 0x42);
    bb_write_sleb32(&callee, 9);
    bb_write_byte(&callee, 0x0B);

    bb_reset(&payload);
    bb_write_uleb(&payload, 2);
    bb_write_uleb(&payload, (uint32_t)(caller.size + 1));
    bb_write_uleb(&payload, 0);
    bb_write_bytes(&payload, caller.data, caller.size);
    bb_write_uleb(&payload, (uint32_t)(callee.size + 1));
    bb_write_uleb(&payload, 0);
    bb_write_bytes(&payload, callee.data, callee.size);
    if (!append_section(&module_bytes, SECTION_CODE, &payload)) {
        bb_free(&payload);
        bb_free(&caller);
        bb_free(&callee);
        bb_free(&module_bytes);
        return 1;
    }

    bb_free(&payload);
    bb_free(&caller);
    bb_free(&callee);

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, NULL);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    cleanup_job(runtime, job, module, &module_bytes, NULL);
    return status == FA_RUNTIME_ERR_TRAP ? 0 : 1;
}

static int test_elem_drop_trap(void) {
    ByteBuffer table_payload = {0};
    bb_write_uleb(&table_payload, 1);
    bb_write_byte(&table_payload, VALTYPE_FUNCREF);
    bb_write_uleb(&table_payload, 0);
    bb_write_uleb(&table_payload, 1);

    ByteBuffer elem_payload = {0};
    bb_write_uleb(&elem_payload, 1);
    bb_write_uleb(&elem_payload, 1);
    bb_write_byte(&elem_payload, 0x00);
    bb_write_uleb(&elem_payload, 1);
    bb_write_uleb(&elem_payload, 0);

    ByteBuffer instructions = {0};
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 0);
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 0);
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 1);
    bb_write_byte(&instructions, 0xFC);
    bb_write_uleb(&instructions, 12);
    bb_write_uleb(&instructions, 0);
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0xFC);
    bb_write_uleb(&instructions, 13);
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 0);
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 0);
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 1);
    bb_write_byte(&instructions, 0xFC);
    bb_write_uleb(&instructions, 12);
    bb_write_uleb(&instructions, 0);
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0x0B);

    ByteBuffer dummy = {0};
    bb_write_byte(&dummy, 0x0B);

    const uint8_t* bodies[] = { instructions.data, dummy.data };
    const size_t sizes[] = { instructions.size, dummy.size };
    ByteBuffer module_bytes = {0};
    if (!build_module_with_sections(&module_bytes,
                                    bodies,
                                    sizes,
                                    2,
                                    &table_payload,
                                    NULL,
                                    &elem_payload,
                                    NULL,
                                    NULL,
                                    0,
                                    NULL,
                                    0)) {
        bb_free(&table_payload);
        bb_free(&elem_payload);
        bb_free(&dummy);
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }
    bb_free(&table_payload);
    bb_free(&elem_payload);
    bb_free(&dummy);

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return status == FA_RUNTIME_ERR_TRAP ? 0 : 1;
}

static int test_table_grow(void) {
    ByteBuffer table_payload = {0};
    bb_write_uleb(&table_payload, 1);
    bb_write_byte(&table_payload, VALTYPE_FUNCREF);
    bb_write_uleb(&table_payload, 0);
    bb_write_uleb(&table_payload, 2);

    ByteBuffer instructions = {0};
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 0);
    bb_write_byte(&instructions, 0x25);
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 1);
    bb_write_byte(&instructions, 0xFC);
    bb_write_uleb(&instructions, 15);
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0x0B);

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module_with_sections(&module_bytes,
                                    bodies,
                                    sizes,
                                    1,
                                    &table_payload,
                                    NULL,
                                    NULL,
                                    NULL,
                                    kResultI32,
                                    1,
                                    NULL,
                                    0)) {
        bb_free(&table_payload);
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }
    bb_free(&table_payload);

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    if (status != FA_RUNTIME_OK) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    const fa_JobValue* value = fa_JobStack_peek(&job->stack, 0);
    if (!value || value->kind != fa_job_value_i32 || value->payload.i32_value != 2) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    if (fa_JobStack_peek(&job->stack, 1) != NULL) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return 0;
}

static int test_simd_v128_const(void) {
    ByteBuffer instructions = {0};
    bb_write_byte(&instructions, 0xFD);
    bb_write_uleb(&instructions, 12);
    for (int i = 0; i < 16; ++i) {
        bb_write_byte(&instructions, (uint8_t)i);
    }
    bb_write_byte(&instructions, 0x0B);

    const uint8_t result_types[] = { VALTYPE_V128 };
    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module(&module_bytes, bodies, sizes, 1, 0, 0, 0, 0, result_types, 1, NULL, 0)) {
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    if (status != FA_RUNTIME_OK) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    const fa_JobValue* value = fa_JobStack_peek(&job->stack, 0);
    const uint8_t expected[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    if (!value || value->kind != fa_job_value_v128 ||
        memcmp(&value->payload.v128_value, expected, sizeof(expected)) != 0) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    if (fa_JobStack_peek(&job->stack, 1) != NULL) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return 0;
}

static int test_simd_i32x4_splat(void) {
    ByteBuffer instructions = {0};
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 7);
    bb_write_byte(&instructions, 0xFD);
    bb_write_uleb(&instructions, 17);
    bb_write_byte(&instructions, 0x0B);

    const uint8_t result_types[] = { VALTYPE_V128 };
    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module(&module_bytes, bodies, sizes, 1, 0, 0, 0, 0, result_types, 1, NULL, 0)) {
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    if (status != FA_RUNTIME_OK) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    const fa_JobValue* value = fa_JobStack_peek(&job->stack, 0);
    const uint32_t expected[4] = {7, 7, 7, 7};
    if (!value || value->kind != fa_job_value_v128 ||
        memcmp(&value->payload.v128_value, expected, sizeof(expected)) != 0) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    if (fa_JobStack_peek(&job->stack, 1) != NULL) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return 0;
}

static int test_simd_v128_load_store(void) {
    ByteBuffer instructions = {0};
    const uint8_t payload[16] = {
        0x10, 0x11, 0x12, 0x13,
        0x14, 0x15, 0x16, 0x17,
        0x18, 0x19, 0x1A, 0x1B,
        0x1C, 0x1D, 0x1E, 0x1F
    };

    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 0);
    bb_write_byte(&instructions, 0xFD);
    bb_write_uleb(&instructions, 0x0c);
    bb_write_bytes(&instructions, payload, sizeof(payload));
    bb_write_byte(&instructions, 0xFD);
    bb_write_uleb(&instructions, 0x0b);
    bb_write_uleb(&instructions, 0);
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 0);
    bb_write_byte(&instructions, 0xFD);
    bb_write_uleb(&instructions, 0x00);
    bb_write_uleb(&instructions, 0);
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0x0B);

    const uint8_t result_types[] = { VALTYPE_V128 };
    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module(&module_bytes, bodies, sizes, 1, 1, 1, 0, 0, result_types, 1, NULL, 0)) {
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    if (status != FA_RUNTIME_OK) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    const fa_JobValue* value = fa_JobStack_peek(&job->stack, 0);
    if (!value || value->kind != fa_job_value_v128 ||
        memcmp(&value->payload.v128_value, payload, sizeof(payload)) != 0) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    if (fa_JobStack_peek(&job->stack, 1) != NULL) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return 0;
}

static int test_simd_i8x16_add(void) {
    ByteBuffer instructions = {0};
    uint8_t left[16] = {0};
    uint8_t right[16] = {0};
    uint8_t expected[16] = {0};
    memset(left, 1, sizeof(left));
    memset(right, 2, sizeof(right));
    memset(expected, 3, sizeof(expected));

    bb_write_byte(&instructions, 0xFD);
    bb_write_uleb(&instructions, 0x0c);
    bb_write_bytes(&instructions, left, sizeof(left));
    bb_write_byte(&instructions, 0xFD);
    bb_write_uleb(&instructions, 0x0c);
    bb_write_bytes(&instructions, right, sizeof(right));
    bb_write_byte(&instructions, 0xFD);
    bb_write_uleb(&instructions, 0x6a);
    bb_write_byte(&instructions, 0x0B);

    const uint8_t result_types[] = { VALTYPE_V128 };
    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module(&module_bytes, bodies, sizes, 1, 0, 0, 0, 0, result_types, 1, NULL, 0)) {
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    if (status != FA_RUNTIME_OK) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    const fa_JobValue* value = fa_JobStack_peek(&job->stack, 0);
    if (!value || value->kind != fa_job_value_v128 ||
        memcmp(&value->payload.v128_value, expected, sizeof(expected)) != 0) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    if (fa_JobStack_peek(&job->stack, 1) != NULL) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return 0;
}

static int test_simd_i8x16_replace_extract(void) {
    ByteBuffer instructions = {0};
    uint8_t zeros[16] = {0};

    bb_write_byte(&instructions, 0xFD);
    bb_write_uleb(&instructions, 0x0c);
    bb_write_bytes(&instructions, zeros, sizeof(zeros));
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 127);
    bb_write_byte(&instructions, 0xFD);
    bb_write_uleb(&instructions, 0x17);
    bb_write_byte(&instructions, 3);
    bb_write_byte(&instructions, 0xFD);
    bb_write_uleb(&instructions, 0x16);
    bb_write_byte(&instructions, 3);
    bb_write_byte(&instructions, 0x0B);

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module(&module_bytes, bodies, sizes, 1, 0, 0, 0, 0, kResultI32, 1, NULL, 0)) {
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    if (status != FA_RUNTIME_OK) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    const fa_JobValue* value = fa_JobStack_peek(&job->stack, 0);
    if (!value || value->kind != fa_job_value_i32 || value->payload.i32_value != 127) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    if (fa_JobStack_peek(&job->stack, 1) != NULL) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return 0;
}

static int test_simd_trunc_sat_f32x4(void) {
    ByteBuffer instructions = {0};
    bb_write_byte(&instructions, 0x43);
    bb_write_f32(&instructions, 3.75f);
    bb_write_byte(&instructions, 0xFD);
    bb_write_uleb(&instructions, 0x13);
    bb_write_byte(&instructions, 0xFD);
    bb_write_uleb(&instructions, 0xdc);
    bb_write_byte(&instructions, 0xFD);
    bb_write_uleb(&instructions, 0x1b);
    bb_write_byte(&instructions, 0);
    bb_write_byte(&instructions, 0x0B);

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module(&module_bytes, bodies, sizes, 1, 0, 0, 0, 0, kResultI32, 1, NULL, 0)) {
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    if (status != FA_RUNTIME_OK) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    const fa_JobValue* value = fa_JobStack_peek(&job->stack, 0);
    if (!value || value->kind != fa_job_value_i32 || value->payload.i32_value != 3) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    if (fa_JobStack_peek(&job->stack, 1) != NULL) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return 0;
}

/* Exercises op_simd_bitwise dispatch (v128.xor) through the SIMD table. */
static int test_simd_v128_bitwise_xor(void) {
    ByteBuffer instructions = {0};
    uint8_t lhs[16];
    uint8_t rhs[16];
    memset(lhs, 0xFF, sizeof(lhs));
    memset(rhs, 0x0F, sizeof(rhs));

    bb_write_byte(&instructions, 0xFD);
    bb_write_uleb(&instructions, 0x0c);
    bb_write_bytes(&instructions, lhs, sizeof(lhs));
    bb_write_byte(&instructions, 0xFD);
    bb_write_uleb(&instructions, 0x0c);
    bb_write_bytes(&instructions, rhs, sizeof(rhs));
    bb_write_byte(&instructions, 0xFD);
    bb_write_uleb(&instructions, 0x51); /* v128.xor */
    bb_write_byte(&instructions, 0xFD);
    bb_write_uleb(&instructions, 0x16); /* i8x16.extract_lane_u */
    bb_write_byte(&instructions, 0x00);
    bb_write_byte(&instructions, 0x0B);

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module(&module_bytes, bodies, sizes, 1, 0, 0, 0, 0, kResultI32, 1, NULL, 0)) {
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    if (status != FA_RUNTIME_OK) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    const fa_JobValue* value = fa_JobStack_peek(&job->stack, 0);
    if (!value || value->kind != fa_job_value_i32 || value->payload.i32_value != 0xF0) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    if (fa_JobStack_peek(&job->stack, 1) != NULL) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return 0;
}

/* Exercises op_simd_i16x8 dispatch (i16x8.add) through the SIMD table. */
static int test_simd_i16x8_add(void) {
    ByteBuffer instructions = {0};
    uint8_t lhs[16] = {4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0};
    uint8_t rhs[16] = {5, 0, 5, 0, 5, 0, 5, 0, 5, 0, 5, 0, 5, 0, 5, 0};

    bb_write_byte(&instructions, 0xFD);
    bb_write_uleb(&instructions, 0x0c);
    bb_write_bytes(&instructions, lhs, sizeof(lhs));
    bb_write_byte(&instructions, 0xFD);
    bb_write_uleb(&instructions, 0x0c);
    bb_write_bytes(&instructions, rhs, sizeof(rhs));
    bb_write_byte(&instructions, 0xFD);
    bb_write_uleb(&instructions, 0x87); /* i16x8.add */
    bb_write_byte(&instructions, 0xFD);
    bb_write_uleb(&instructions, 0x18); /* i16x8.extract_lane_s */
    bb_write_byte(&instructions, 0x00);
    bb_write_byte(&instructions, 0x0B);

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module(&module_bytes, bodies, sizes, 1, 0, 0, 0, 0, kResultI32, 1, NULL, 0)) {
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    if (status != FA_RUNTIME_OK) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    const fa_JobValue* value = fa_JobStack_peek(&job->stack, 0);
    if (!value || value->kind != fa_job_value_i32 || value->payload.i32_value != 9) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    if (fa_JobStack_peek(&job->stack, 1) != NULL) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return 0;
}

/* Exercises op_simd_i64x2 dispatch (i64x2.add) through the SIMD table. */
static int test_simd_i64x2_add(void) {
    ByteBuffer instructions = {0};
    uint8_t lhs[16] = {10, 0, 0, 0, 0, 0, 0, 0, 10, 0, 0, 0, 0, 0, 0, 0};
    uint8_t rhs[16] = {20, 0, 0, 0, 0, 0, 0, 0, 20, 0, 0, 0, 0, 0, 0, 0};

    bb_write_byte(&instructions, 0xFD);
    bb_write_uleb(&instructions, 0x0c);
    bb_write_bytes(&instructions, lhs, sizeof(lhs));
    bb_write_byte(&instructions, 0xFD);
    bb_write_uleb(&instructions, 0x0c);
    bb_write_bytes(&instructions, rhs, sizeof(rhs));
    bb_write_byte(&instructions, 0xFD);
    bb_write_uleb(&instructions, 0xb9); /* i64x2.add */
    bb_write_byte(&instructions, 0xFD);
    bb_write_uleb(&instructions, 0x1d); /* i64x2.extract_lane */
    bb_write_byte(&instructions, 0x00);
    bb_write_byte(&instructions, 0x0B);

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module(&module_bytes, bodies, sizes, 1, 0, 0, 0, 0, kResultI64, 1, NULL, 0)) {
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    if (status != FA_RUNTIME_OK) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    const fa_JobValue* value = fa_JobStack_peek(&job->stack, 0);
    if (!value || value->kind != fa_job_value_i64 || value->payload.i64_value != 30) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    if (fa_JobStack_peek(&job->stack, 1) != NULL) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return 0;
}

/* Exercises op_simd_cmp dispatch (i32x4.eq) through the SIMD table. */
static int test_simd_i32x4_eq(void) {
    ByteBuffer instructions = {0};
    uint8_t lhs[16] = {7, 0, 0, 0, 7, 0, 0, 0, 7, 0, 0, 0, 7, 0, 0, 0};
    uint8_t rhs[16] = {7, 0, 0, 0, 7, 0, 0, 0, 7, 0, 0, 0, 7, 0, 0, 0};

    bb_write_byte(&instructions, 0xFD);
    bb_write_uleb(&instructions, 0x0c);
    bb_write_bytes(&instructions, lhs, sizeof(lhs));
    bb_write_byte(&instructions, 0xFD);
    bb_write_uleb(&instructions, 0x0c);
    bb_write_bytes(&instructions, rhs, sizeof(rhs));
    bb_write_byte(&instructions, 0xFD);
    bb_write_uleb(&instructions, 0x37); /* i32x4.eq */
    bb_write_byte(&instructions, 0xFD);
    bb_write_uleb(&instructions, 0x1b); /* i32x4.extract_lane */
    bb_write_byte(&instructions, 0x00);
    bb_write_byte(&instructions, 0x0B);

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module(&module_bytes, bodies, sizes, 1, 0, 0, 0, 0, kResultI32, 1, NULL, 0)) {
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    if (status != FA_RUNTIME_OK) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    const fa_JobValue* value = fa_JobStack_peek(&job->stack, 0);
    if (!value || value->kind != fa_job_value_i32 || value->payload.i32_value != -1) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    if (fa_JobStack_peek(&job->stack, 1) != NULL) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return 0;
}

/* Exercises op_simd_i32x4 dispatch (i32x4.mul) through the SIMD table. */
static int test_simd_i32x4_mul(void) {
    ByteBuffer instructions = {0};
    uint8_t lhs[16] = {3, 0, 0, 0, 3, 0, 0, 0, 3, 0, 0, 0, 3, 0, 0, 0};
    uint8_t rhs[16] = {5, 0, 0, 0, 5, 0, 0, 0, 5, 0, 0, 0, 5, 0, 0, 0};

    bb_write_byte(&instructions, 0xFD);
    bb_write_uleb(&instructions, 0x0c);
    bb_write_bytes(&instructions, lhs, sizeof(lhs));
    bb_write_byte(&instructions, 0xFD);
    bb_write_uleb(&instructions, 0x0c);
    bb_write_bytes(&instructions, rhs, sizeof(rhs));
    bb_write_byte(&instructions, 0xFD);
    bb_write_uleb(&instructions, 0xa4); /* i32x4.mul */
    bb_write_byte(&instructions, 0xFD);
    bb_write_uleb(&instructions, 0x1b); /* i32x4.extract_lane */
    bb_write_byte(&instructions, 0x00);
    bb_write_byte(&instructions, 0x0B);

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module(&module_bytes, bodies, sizes, 1, 0, 0, 0, 0, kResultI32, 1, NULL, 0)) {
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    if (status != FA_RUNTIME_OK) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    const fa_JobValue* value = fa_JobStack_peek(&job->stack, 0);
    if (!value || value->kind != fa_job_value_i32 || value->payload.i32_value != 15) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    if (fa_JobStack_peek(&job->stack, 1) != NULL) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return 0;
}

/* Exercises op_simd_f32x4 dispatch (f32x4.add) through the SIMD table. */
static int test_simd_f32x4_add(void) {
    ByteBuffer instructions = {0};

    bb_write_byte(&instructions, 0xFD);
    bb_write_uleb(&instructions, 0x0c);
    bb_write_f32(&instructions, 1.5f);
    bb_write_f32(&instructions, 1.5f);
    bb_write_f32(&instructions, 1.5f);
    bb_write_f32(&instructions, 1.5f);
    bb_write_byte(&instructions, 0xFD);
    bb_write_uleb(&instructions, 0x0c);
    bb_write_f32(&instructions, 2.25f);
    bb_write_f32(&instructions, 2.25f);
    bb_write_f32(&instructions, 2.25f);
    bb_write_f32(&instructions, 2.25f);
    bb_write_byte(&instructions, 0xFD);
    bb_write_uleb(&instructions, 0xc9); /* f32x4.add */
    bb_write_byte(&instructions, 0xFD);
    bb_write_uleb(&instructions, 0x1f); /* f32x4.extract_lane */
    bb_write_byte(&instructions, 0x00);
    bb_write_byte(&instructions, 0x0B);

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module(&module_bytes, bodies, sizes, 1, 0, 0, 0, 0, kResultF32, 1, NULL, 0)) {
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    if (status != FA_RUNTIME_OK) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    const fa_JobValue* value = fa_JobStack_peek(&job->stack, 0);
    if (!value || value->kind != fa_job_value_f32 ||
        fabsf(value->payload.f32_value - 3.75f) > 0.0001f) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    if (fa_JobStack_peek(&job->stack, 1) != NULL) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return 0;
}

/* Exercises op_simd_relaxed dispatch (f32x4.relaxed_min) through the SIMD table. */
static int test_simd_f32x4_relaxed_min(void) {
    ByteBuffer instructions = {0};

    bb_write_byte(&instructions, 0xFD);
    bb_write_uleb(&instructions, 0x0c);
    bb_write_f32(&instructions, 1.0f);
    bb_write_f32(&instructions, 1.0f);
    bb_write_f32(&instructions, 1.0f);
    bb_write_f32(&instructions, 1.0f);
    bb_write_byte(&instructions, 0xFD);
    bb_write_uleb(&instructions, 0x0c);
    bb_write_f32(&instructions, 2.0f);
    bb_write_f32(&instructions, 2.0f);
    bb_write_f32(&instructions, 2.0f);
    bb_write_f32(&instructions, 2.0f);
    bb_write_byte(&instructions, 0xFD);
    bb_write_uleb(&instructions, 0x10d); /* f32x4.relaxed_min */
    bb_write_byte(&instructions, 0xFD);
    bb_write_uleb(&instructions, 0x1f); /* f32x4.extract_lane */
    bb_write_byte(&instructions, 0x00);
    bb_write_byte(&instructions, 0x0B);

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module(&module_bytes, bodies, sizes, 1, 0, 0, 0, 0, kResultF32, 1, NULL, 0)) {
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    if (status != FA_RUNTIME_OK) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    const fa_JobValue* value = fa_JobStack_peek(&job->stack, 0);
    if (!value || value->kind != fa_job_value_f32 ||
        fabsf(value->payload.f32_value - 1.0f) > 0.0001f) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    if (fa_JobStack_peek(&job->stack, 1) != NULL) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return 0;
}

/* Exercises op_simd_memlane (v128.load32_lane) load + lane-index path. */
static int test_simd_v128_load32_lane(void) {
    ByteBuffer instructions = {0};
    const int32_t marker = 0x33333333; /* 858993459, positive sleb32 */
    const uint8_t zeros[16] = {0};

    /* Seed memory[0] with the marker via i32.store. */
    bb_write_byte(&instructions, 0x41);          /* i32.const 0 (store addr) */
    bb_write_sleb32(&instructions, 0);
    bb_write_byte(&instructions, 0x41);          /* i32.const marker */
    bb_write_sleb32(&instructions, marker);
    bb_write_byte(&instructions, 0x36);          /* i32.store */
    bb_write_uleb(&instructions, 2);             /* align */
    bb_write_uleb(&instructions, 0);             /* offset */

    /* Load the marker into lane 1 of a zeroed vector. */
    bb_write_byte(&instructions, 0x41);          /* i32.const 0 (load base addr) */
    bb_write_sleb32(&instructions, 0);
    bb_write_byte(&instructions, 0xFD);          /* v128.const zeros */
    bb_write_uleb(&instructions, 0x0c);
    bb_write_bytes(&instructions, zeros, sizeof(zeros));
    bb_write_byte(&instructions, 0xFD);          /* v128.load32_lane */
    bb_write_uleb(&instructions, 0x56);
    bb_write_uleb(&instructions, 2);             /* align */
    bb_write_uleb(&instructions, 0);             /* offset */
    bb_write_byte(&instructions, 1);             /* lane index */
    bb_write_byte(&instructions, 0xFD);          /* i32x4.extract_lane */
    bb_write_uleb(&instructions, 0x1b);
    bb_write_byte(&instructions, 1);             /* lane index */
    bb_write_byte(&instructions, 0x0B);

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module(&module_bytes, bodies, sizes, 1, 1, 1, 0, 0, kResultI32, 1, NULL, 0)) {
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    if (status != FA_RUNTIME_OK) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    const fa_JobValue* value = fa_JobStack_peek(&job->stack, 0);
    if (!value || value->kind != fa_job_value_i32 || value->payload.i32_value != marker) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    if (fa_JobStack_peek(&job->stack, 1) != NULL) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return 0;
}

/*
 * A multi-memory SIMD lane memarg carries five forwarded immediates including
 * the 0xFD subopcode. This guards against the former four-entry window
 * silently dropping the memory index.
 */
static int test_simd_multi_memory_load32_lane(void) {
    test_set_env("FAYASM_MICROCODE", "1");
    ByteBuffer memory_payload = {0};
    bb_write_uleb(&memory_payload, 2);
    bb_write_byte(&memory_payload, 0x00);
    bb_write_uleb(&memory_payload, 1);
    bb_write_byte(&memory_payload, 0x00);
    bb_write_uleb(&memory_payload, 1);

    ByteBuffer instructions = {0};
    const int32_t marker = 0x33333333;
    const uint8_t zeros[16] = {0};

    bb_write_byte(&instructions, 0x41);          /* i32.const 0 (store addr) */
    bb_write_sleb32(&instructions, 0);
    bb_write_byte(&instructions, 0x41);          /* i32.const marker */
    bb_write_sleb32(&instructions, marker);
    bb_write_byte(&instructions, 0x36);          /* i32.store memory 1 */
    bb_write_uleb(&instructions, 1);             /* memory index */
    bb_write_uleb(&instructions, 2);             /* align */
    bb_write_uleb(&instructions, 0);             /* offset */

    bb_write_byte(&instructions, 0x41);          /* i32.const 0 (load addr) */
    bb_write_sleb32(&instructions, 0);
    bb_write_byte(&instructions, 0xFD);          /* v128.const zeros */
    bb_write_uleb(&instructions, 0x0c);
    bb_write_bytes(&instructions, zeros, sizeof(zeros));
    bb_write_byte(&instructions, 0xFD);          /* v128.load32_lane memory 1 */
    bb_write_uleb(&instructions, 0x56);
    bb_write_uleb(&instructions, 1);             /* memory index */
    bb_write_uleb(&instructions, 2);             /* align */
    bb_write_uleb(&instructions, 0);             /* offset */
    bb_write_byte(&instructions, 1);             /* lane index */
    bb_write_byte(&instructions, 0xFD);          /* i32x4.extract_lane */
    bb_write_uleb(&instructions, 0x1b);
    bb_write_byte(&instructions, 1);
    bb_write_byte(&instructions, 0x0B);

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module_with_custom_memory(&module_bytes, bodies, sizes, 1,
                                         &memory_payload, kResultI32, 1, NULL, 0)) {
        bb_free(&memory_payload);
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }
    bb_free(&memory_payload);

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    runtime->jit_context.config.min_ram_bytes = 0;
    runtime->jit_context.config.min_cpu_count = 1;
    runtime->jit_context.config.min_executed_ops = 0;
    runtime->jit_context.config.min_hot_loop_hits = 0;
    runtime->jit_context.config.min_advantage_score = 0;
    runtime->jit_context.config.execute_sequences = true;
    for (unsigned repeat = 0; repeat < 4; ++repeat) {
        const int status = fa_Runtime_executeJob(runtime, job, 0);
        const fa_JobValue* value = fa_JobStack_peek(&job->stack, 0);
        if (status != FA_RUNTIME_OK || !value || value->kind != fa_job_value_i32 ||
            value->payload.i32_value != marker || fa_JobStack_peek(&job->stack, 1) != NULL ||
            (repeat > 1 && runtime->jit_sequence_ops == 0)) {
            cleanup_job(runtime, job, module, &module_bytes, &instructions);
            return 1;
        }
    }

    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return 0;
}

/* Exercises op_simd_memlane (v128.store32_lane) store + lane-index path. */
static int test_simd_v128_store32_lane(void) {
    ByteBuffer instructions = {0};
    /* Distinct little-endian 32-bit lanes so lane selection is observable. */
    const uint8_t lanes[16] = {
        0x11, 0x11, 0x11, 0x11,  /* lane 0 = 0x11111111 */
        0x22, 0x22, 0x22, 0x22,  /* lane 1 = 0x22222222 */
        0x33, 0x33, 0x33, 0x33,  /* lane 2 = 0x33333333 */
        0x44, 0x44, 0x44, 0x44   /* lane 3 = 0x44444444 */
    };
    const int32_t expected = 0x33333333; /* lane 2 */

    bb_write_byte(&instructions, 0x41);          /* i32.const 0 (store base addr) */
    bb_write_sleb32(&instructions, 0);
    bb_write_byte(&instructions, 0xFD);          /* v128.const lanes */
    bb_write_uleb(&instructions, 0x0c);
    bb_write_bytes(&instructions, lanes, sizeof(lanes));
    bb_write_byte(&instructions, 0xFD);          /* v128.store32_lane */
    bb_write_uleb(&instructions, 0x5a);
    bb_write_uleb(&instructions, 2);             /* align */
    bb_write_uleb(&instructions, 0);             /* offset */
    bb_write_byte(&instructions, 2);             /* lane index */
    bb_write_byte(&instructions, 0x41);          /* i32.const 0 (load addr) */
    bb_write_sleb32(&instructions, 0);
    bb_write_byte(&instructions, 0x28);          /* i32.load */
    bb_write_uleb(&instructions, 2);             /* align */
    bb_write_uleb(&instructions, 0);             /* offset */
    bb_write_byte(&instructions, 0x0B);

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module(&module_bytes, bodies, sizes, 1, 1, 1, 0, 0, kResultI32, 1, NULL, 0)) {
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    if (status != FA_RUNTIME_OK) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    const fa_JobValue* value = fa_JobStack_peek(&job->stack, 0);
    if (!value || value->kind != fa_job_value_i32 || value->payload.i32_value != expected) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    if (fa_JobStack_peek(&job->stack, 1) != NULL) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return 0;
}

/* Exercises op_simd_f64x2 dispatch (f64x2.add) plus f64x2.extract_lane. */
static int test_simd_f64x2_add(void) {
    ByteBuffer instructions = {0};

    bb_write_byte(&instructions, 0xFD);          /* v128.const {1.5, 1.5} */
    bb_write_uleb(&instructions, 0x0c);
    bb_write_f64(&instructions, 1.5);
    bb_write_f64(&instructions, 1.5);
    bb_write_byte(&instructions, 0xFD);          /* v128.const {2.25, 2.25} */
    bb_write_uleb(&instructions, 0x0c);
    bb_write_f64(&instructions, 2.25);
    bb_write_f64(&instructions, 2.25);
    bb_write_byte(&instructions, 0xFD);          /* f64x2.add */
    bb_write_uleb(&instructions, 0xd4);
    bb_write_byte(&instructions, 0xFD);          /* f64x2.extract_lane */
    bb_write_uleb(&instructions, 0x21);
    bb_write_byte(&instructions, 0x01);          /* lane 1 */
    bb_write_byte(&instructions, 0x0B);

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module(&module_bytes, bodies, sizes, 1, 0, 0, 0, 0, kResultF64, 1, NULL, 0)) {
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    if (status != FA_RUNTIME_OK) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    const fa_JobValue* value = fa_JobStack_peek(&job->stack, 0);
    if (!value || value->kind != fa_job_value_f64 ||
        fabs(value->payload.f64_value - 3.75) > 0.0001) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    if (fa_JobStack_peek(&job->stack, 1) != NULL) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return 0;
}

static int test_i32_clz(void) {
    ByteBuffer instructions = {0};
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 1);
    bb_write_byte(&instructions, 0x67);
    bb_write_byte(&instructions, 0x0B);

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module(&module_bytes, bodies, sizes, 1, 0, 0, 0, 0, kResultI32, 1, NULL, 0)) {
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    if (status != FA_RUNTIME_OK) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    const fa_JobValue* value = fa_JobStack_peek(&job->stack, 0);
    if (!value || value->kind != fa_job_value_i32 || value->payload.i32_value != 31) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return 0;
}

static int test_f32_abs(void) {
    ByteBuffer instructions = {0};
    bb_write_byte(&instructions, 0x43);
    bb_write_f32(&instructions, -1.5f);
    bb_write_byte(&instructions, 0x8B);
    bb_write_byte(&instructions, 0x0B);

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module(&module_bytes, bodies, sizes, 1, 0, 0, 0, 0, kResultF32, 1, NULL, 0)) {
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    if (status != FA_RUNTIME_OK) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    const fa_JobValue* value = fa_JobStack_peek(&job->stack, 0);
    if (!value || value->kind != fa_job_value_f32 || fabsf(value->payload.f32_value - 1.5f) > 0.0001f) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return 0;
}

static int test_local_get_set(void) {
    ByteBuffer locals = {0};
    bb_write_uleb(&locals, 1);
    bb_write_uleb(&locals, 1);
    bb_write_byte(&locals, VALTYPE_I32);

    ByteBuffer instructions = {0};
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 7);
    bb_write_byte(&instructions, 0x21);
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0x20);
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0x0B);

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    const uint8_t* locals_list[] = { locals.data };
    const size_t locals_sizes[] = { locals.size };
    ByteBuffer module_bytes = {0};
    if (!build_module_with_locals(&module_bytes,
                                  bodies,
                                  sizes,
                                  locals_list,
                                  locals_sizes,
                                  1,
                                  NULL,
                                  NULL,
                                  0,
                                  0,
                                  0,
                                  0,
                                  kResultI32,
                                  1,
                                  NULL,
                                  0)) {
        bb_free(&locals);
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }
    bb_free(&locals);

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    if (status != FA_RUNTIME_OK) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    const fa_JobValue* value = fa_JobStack_peek(&job->stack, 0);
    if (!value || value->kind != fa_job_value_i32 || value->payload.i32_value != 7) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return 0;
}

static int test_local_tee(void) {
    ByteBuffer locals = {0};
    bb_write_uleb(&locals, 1);
    bb_write_uleb(&locals, 1);
    bb_write_byte(&locals, VALTYPE_I32);

    ByteBuffer instructions = {0};
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 9);
    bb_write_byte(&instructions, 0x22);
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 1);
    bb_write_byte(&instructions, 0x6A);
    bb_write_byte(&instructions, 0x0B);

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    const uint8_t* locals_list[] = { locals.data };
    const size_t locals_sizes[] = { locals.size };
    ByteBuffer module_bytes = {0};
    if (!build_module_with_locals(&module_bytes,
                                  bodies,
                                  sizes,
                                  locals_list,
                                  locals_sizes,
                                  1,
                                  NULL,
                                  NULL,
                                  0,
                                  0,
                                  0,
                                  0,
                                  kResultI32,
                                  1,
                                  NULL,
                                  0)) {
        bb_free(&locals);
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }
    bb_free(&locals);

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    if (status != FA_RUNTIME_OK) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    const fa_JobValue* value = fa_JobStack_peek(&job->stack, 0);
    if (!value || value->kind != fa_job_value_i32 || value->payload.i32_value != 10) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return 0;
}

static int test_br_if_stack_effect(void) {
    ByteBuffer instructions = {0};
    bb_write_byte(&instructions, 0x02);
    bb_write_byte(&instructions, 0x7F);
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 0);
    bb_write_byte(&instructions, 0x0D);
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 7);
    bb_write_byte(&instructions, 0x0B);
    bb_write_byte(&instructions, 0x0B);

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module(&module_bytes, bodies, sizes, 1, 0, 0, 0, 0, kResultI32, 1, NULL, 0)) {
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    if (status != FA_RUNTIME_OK) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    const fa_JobValue* value = fa_JobStack_peek(&job->stack, 0);
    if (!value || value->kind != fa_job_value_i32 || value->payload.i32_value != 7) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    if (fa_JobStack_peek(&job->stack, 1) != NULL) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return 0;
}

static int test_i64_add(void) {
    ByteBuffer instructions = {0};
    bb_write_byte(&instructions, 0x42);
    bb_write_sleb32(&instructions, 10);
    bb_write_byte(&instructions, 0x42);
    bb_write_sleb32(&instructions, 32);
    bb_write_byte(&instructions, 0x7C);
    bb_write_byte(&instructions, 0x0B);

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module(&module_bytes, bodies, sizes, 1, 0, 0, 0, 0, kResultI64, 1, NULL, 0)) {
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    if (status != FA_RUNTIME_OK) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    const fa_JobValue* value = fa_JobStack_peek(&job->stack, 0);
    if (!value || value->kind != fa_job_value_i64 || value->payload.i64_value != 42) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return 0;
}

static int test_f64_mul(void) {
    ByteBuffer instructions = {0};
    bb_write_byte(&instructions, 0x44);
    bb_write_f64(&instructions, 2.5);
    bb_write_byte(&instructions, 0x44);
    bb_write_f64(&instructions, 4.0);
    bb_write_byte(&instructions, 0xA2);
    bb_write_byte(&instructions, 0x0B);

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module(&module_bytes, bodies, sizes, 1, 0, 0, 0, 0, kResultF64, 1, NULL, 0)) {
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    if (status != FA_RUNTIME_OK) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    const fa_JobValue* value = fa_JobStack_peek(&job->stack, 0);
    if (!value || value->kind != fa_job_value_f64 || fabs(value->payload.f64_value - 10.0) > 0.0001) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return 0;
}

static int test_trunc_f32_nan_trap(void) {
    ByteBuffer instructions = {0};
    bb_write_byte(&instructions, 0x43);
    bb_write_f32(&instructions, NAN);
    bb_write_byte(&instructions, 0xA8);
    bb_write_byte(&instructions, 0x0B);

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module(&module_bytes, bodies, sizes, 1, 0, 0, 0, 0, kResultI32, 1, NULL, 0)) {
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return status == FA_RUNTIME_ERR_TRAP ? 0 : 1;
}

static int test_trunc_f32_overflow_trap(void) {
    ByteBuffer instructions = {0};
    bb_write_byte(&instructions, 0x43);
    bb_write_f32(&instructions, 2147483648.0f);
    bb_write_byte(&instructions, 0xA8);
    bb_write_byte(&instructions, 0x0B);

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module(&module_bytes, bodies, sizes, 1, 0, 0, 0, 0, kResultI32, 1, NULL, 0)) {
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return status == FA_RUNTIME_ERR_TRAP ? 0 : 1;
}

static int test_trunc_f64_overflow_trap(void) {
    ByteBuffer instructions = {0};
    bb_write_byte(&instructions, 0x44);
    bb_write_f64(&instructions, (double)INT64_MAX * 2.0);
    bb_write_byte(&instructions, 0xB0);
    bb_write_byte(&instructions, 0x0B);

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module(&module_bytes, bodies, sizes, 1, 0, 0, 0, 0, kResultI64, 1, NULL, 0)) {
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return status == FA_RUNTIME_ERR_TRAP ? 0 : 1;
}

static int test_if_else_false(void) {
    ByteBuffer instructions = {0};
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 0);
    bb_write_byte(&instructions, 0x04);
    bb_write_byte(&instructions, 0x7F);
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 1);
    bb_write_byte(&instructions, 0x05);
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 2);
    bb_write_byte(&instructions, 0x0B);
    bb_write_byte(&instructions, 0x0B);

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module(&module_bytes, bodies, sizes, 1, 0, 0, 0, 0, kResultI32, 1, NULL, 0)) {
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    if (status != FA_RUNTIME_OK) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    const fa_JobValue* value = fa_JobStack_peek(&job->stack, 0);
    if (!value || value->kind != fa_job_value_i32 || value->payload.i32_value != 2) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    if (fa_JobStack_peek(&job->stack, 1) != NULL) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return 0;
}

static int test_block_result_br(void) {
    ByteBuffer instructions = {0};
    bb_write_byte(&instructions, 0x02);
    bb_write_byte(&instructions, 0x7F);
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 3);
    bb_write_byte(&instructions, 0x0C);
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 9);
    bb_write_byte(&instructions, 0x0B);
    bb_write_byte(&instructions, 0x0B);

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module(&module_bytes, bodies, sizes, 1, 0, 0, 0, 0, kResultI32, 1, NULL, 0)) {
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    if (status != FA_RUNTIME_OK) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    const fa_JobValue* value = fa_JobStack_peek(&job->stack, 0);
    if (!value || value->kind != fa_job_value_i32 || value->payload.i32_value != 3) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    if (fa_JobStack_peek(&job->stack, 1) != NULL) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return 0;
}

static int test_global_get_initializer(void) {
    ByteBuffer globals = {0};
    bb_write_uleb(&globals, 2);
    bb_write_byte(&globals, VALTYPE_I32);
    bb_write_byte(&globals, 0);
    bb_write_byte(&globals, 0x41);
    bb_write_sleb32(&globals, 5);
    bb_write_byte(&globals, 0x0B);
    bb_write_byte(&globals, VALTYPE_I32);
    bb_write_byte(&globals, 0);
    bb_write_byte(&globals, 0x23);
    bb_write_uleb(&globals, 0);
    bb_write_byte(&globals, 0x0B);

    ByteBuffer instructions = {0};
    bb_write_byte(&instructions, 0x23);
    bb_write_uleb(&instructions, 1);
    bb_write_byte(&instructions, 0x0B);

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module_with_locals(&module_bytes,
                                  bodies,
                                  sizes,
                                  NULL,
                                  NULL,
                                  1,
                                  NULL,
                                  &globals,
                                  0,
                                  0,
                                  0,
                                  0,
                                  kResultI32,
                                  1,
                                  NULL,
                                  0)) {
        bb_free(&globals);
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }
    bb_free(&globals);

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    if (status != FA_RUNTIME_OK) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    const fa_JobValue* value = fa_JobStack_peek(&job->stack, 0);
    if (!value || value->kind != fa_job_value_i32 || value->payload.i32_value != 5) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return 0;
}

static int test_global_import_initializer(void) {
    ByteBuffer imports = {0};
    bb_write_uleb(&imports, 1);
    bb_write_string(&imports, "env");
    bb_write_string(&imports, "g0");
    bb_write_byte(&imports, 0x03);
    bb_write_byte(&imports, VALTYPE_I32);
    bb_write_byte(&imports, 0);

    ByteBuffer globals = {0};
    bb_write_uleb(&globals, 1);
    bb_write_byte(&globals, VALTYPE_I32);
    bb_write_byte(&globals, 0);
    bb_write_byte(&globals, 0x23);
    bb_write_uleb(&globals, 0);
    bb_write_byte(&globals, 0x0B);

    ByteBuffer instructions = {0};
    bb_write_byte(&instructions, 0x23);
    bb_write_uleb(&instructions, 1);
    bb_write_byte(&instructions, 0x0B);

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module_with_locals(&module_bytes,
                                  bodies,
                                  sizes,
                                  NULL,
                                  NULL,
                                  1,
                                  &imports,
                                  &globals,
                                  0,
                                  0,
                                  0,
                                  0,
                                  kResultI32,
                                  1,
                                  NULL,
                                  0)) {
        bb_free(&imports);
        bb_free(&globals);
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }
    bb_free(&imports);
    bb_free(&globals);

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    fa_JobValue import_value = {0};
    import_value.kind = fa_job_value_i32;
    import_value.is_signed = true;
    import_value.bit_width = 32U;
    import_value.payload.i32_value = 11;
    if (fa_Runtime_setImportedGlobal(runtime, 0, &import_value) != FA_RUNTIME_OK) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    if (status != FA_RUNTIME_OK) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    const fa_JobValue* value = fa_JobStack_peek(&job->stack, 0);
    if (!value || value->kind != fa_job_value_i32 || value->payload.i32_value != 11) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return 0;
}

static int test_block_result_arity_trap(void) {
    ByteBuffer instructions = {0};
    bb_write_byte(&instructions, 0x02);
    bb_write_sleb32(&instructions, 0);
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 1);
    bb_write_byte(&instructions, 0x0B);
    bb_write_byte(&instructions, 0x0B);

    const uint8_t result_types[] = { VALTYPE_I32, VALTYPE_I64 };
    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module(&module_bytes, bodies, sizes, 1, 0, 0, 0, 0, result_types, 2, NULL, 0)) {
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return status == FA_RUNTIME_ERR_TRAP ? 0 : 1;
}

static int test_br_to_end(void) {
    ByteBuffer instructions = {0};
    bb_write_byte(&instructions, 0x02);
    bb_write_byte(&instructions, 0x7F);
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 1);
    bb_write_byte(&instructions, 0x0C);
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 2);
    bb_write_byte(&instructions, 0x0B);
    bb_write_byte(&instructions, 0x0B);

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module(&module_bytes, bodies, sizes, 1, 0, 0, 0, 0, kResultI32, 1, NULL, 0)) {
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    if (status != FA_RUNTIME_OK) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    const fa_JobValue* value = fa_JobStack_peek(&job->stack, 0);
    if (!value || value->kind != fa_job_value_i32 || value->payload.i32_value != 1) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    if (fa_JobStack_peek(&job->stack, 1) != NULL) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return 0;
}

static int test_br_table_branch(void) {
    ByteBuffer instructions = {0};
    bb_write_byte(&instructions, 0x02);
    bb_write_byte(&instructions, 0x7F);
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 7);
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 0);
    bb_write_byte(&instructions, 0x0E);
    bb_write_uleb(&instructions, 1);
    bb_write_uleb(&instructions, 0);
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 5);
    bb_write_byte(&instructions, 0x0B);
    bb_write_byte(&instructions, 0x0B);

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module(&module_bytes, bodies, sizes, 1, 0, 0, 0, 0, kResultI32, 1, NULL, 0)) {
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    if (status != FA_RUNTIME_OK) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    const fa_JobValue* value = fa_JobStack_peek(&job->stack, 0);
    if (!value || value->kind != fa_job_value_i32 || value->payload.i32_value != 7) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    if (fa_JobStack_peek(&job->stack, 1) != NULL) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return 0;
}

static int test_loop_label_result(void) {
    ByteBuffer locals = {0};
    bb_write_uleb(&locals, 1);
    bb_write_uleb(&locals, 1);
    bb_write_byte(&locals, VALTYPE_I32);

    ByteBuffer instructions = {0};
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 5);
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 0);
    bb_write_byte(&instructions, 0x21);
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0x03);
    bb_write_byte(&instructions, 0x7F);
    bb_write_byte(&instructions, 0x20);
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0x45);
    bb_write_byte(&instructions, 0x04);
    bb_write_byte(&instructions, 0x40);
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 1);
    bb_write_byte(&instructions, 0x21);
    bb_write_uleb(&instructions, 0);
    /* The loop label takes the loop's parameters (none), so the back edge
     * discards this operand; only falling out of the loop yields its i32. */
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 99);
    bb_write_byte(&instructions, 0x0C);
    bb_write_uleb(&instructions, 1);
    bb_write_byte(&instructions, 0x0B);
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 7);
    bb_write_byte(&instructions, 0x0B);
    bb_write_byte(&instructions, 0x6A);
    bb_write_byte(&instructions, 0x0B);

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    const uint8_t* locals_list[] = { locals.data };
    const size_t locals_sizes[] = { locals.size };
    ByteBuffer module_bytes = {0};
    if (!build_module_with_locals(&module_bytes,
                                  bodies,
                                  sizes,
                                  locals_list,
                                  locals_sizes,
                                  1,
                                  NULL,
                                  NULL,
                                  0,
                                  0,
                                  0,
                                  0,
                                  kResultI32,
                                  1,
                                  NULL,
                                  0)) {
        bb_free(&locals);
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }
    bb_free(&locals);

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    if (status != FA_RUNTIME_OK) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    const fa_JobValue* value = fa_JobStack_peek(&job->stack, 0);
    if (!value || value->kind != fa_job_value_i32 || value->payload.i32_value != 12) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    if (fa_JobStack_peek(&job->stack, 1) != NULL) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return 0;
}

static int test_loop_label_type_mismatch_trap(void) {
    const uint8_t loop_params[] = { VALTYPE_I32 };
    TypeSpec types[2] = {0};
    types[0].param_types = NULL;
    types[0].param_count = 0;
    types[0].result_types = NULL;
    types[0].result_count = 0;
    types[1].param_types = loop_params;
    types[1].param_count = 1;
    types[1].result_types = NULL;
    types[1].result_count = 0;

    ByteBuffer instructions = {0};
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 1);
    bb_write_byte(&instructions, 0x03);
    bb_write_sleb32(&instructions, 1);
    bb_write_byte(&instructions, 0x43);
    bb_write_f32(&instructions, 0.0f);
    bb_write_byte(&instructions, 0x0C);
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0x0B);
    bb_write_byte(&instructions, 0x0B);

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module_with_types(&module_bytes, bodies, sizes, 1, types, 2)) {
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return status == FA_RUNTIME_ERR_TRAP ? 0 : 1;
}

static int test_global_get_set(void) {
    ByteBuffer globals = {0};
    bb_write_uleb(&globals, 1);
    bb_write_byte(&globals, VALTYPE_I32);
    bb_write_byte(&globals, 1);
    bb_write_byte(&globals, 0x41);
    bb_write_sleb32(&globals, 4);
    bb_write_byte(&globals, 0x0B);

    ByteBuffer instructions = {0};
    bb_write_byte(&instructions, 0x23);
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 6);
    bb_write_byte(&instructions, 0x6A);
    bb_write_byte(&instructions, 0x24);
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0x23);
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0x0B);

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module_with_locals(&module_bytes,
                                  bodies,
                                  sizes,
                                  NULL,
                                  NULL,
                                  1,
                                  NULL,
                                  &globals,
                                  0,
                                  0,
                                  0,
                                  0,
                                  kResultI32,
                                  1,
                                  NULL,
                                  0)) {
        bb_free(&globals);
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }
    bb_free(&globals);

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    if (status != FA_RUNTIME_OK) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    const fa_JobValue* value = fa_JobStack_peek(&job->stack, 0);
    if (!value || value->kind != fa_job_value_i32 || value->payload.i32_value != 10) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return 0;
}

static int test_ref_ops_basic(void) {
    ByteBuffer instructions = {0};
    bb_write_byte(&instructions, 0xD0);
    bb_write_byte(&instructions, VALTYPE_FUNCREF);
    bb_write_byte(&instructions, 0xD1);
    bb_write_byte(&instructions, 0xD2);
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0xD1);
    bb_write_byte(&instructions, 0x0B);

    ByteBuffer dummy = {0};
    bb_write_byte(&dummy, 0x0B);

    const uint8_t* bodies[] = { instructions.data, dummy.data };
    const size_t sizes[] = { instructions.size, dummy.size };
    const uint8_t result_types[] = { VALTYPE_I32, VALTYPE_I32 };
    ByteBuffer module_bytes = {0};
    if (!build_module(&module_bytes,
                      bodies,
                      sizes,
                      2,
                      0,
                      0,
                      0,
                      0,
                      result_types,
                      2,
                      NULL,
                      0)) {
        bb_free(&dummy);
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }
    bb_free(&dummy);

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    if (status != FA_RUNTIME_OK) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    const fa_JobValue* second = fa_JobStack_peek(&job->stack, 0);
    if (!second || second->kind != fa_job_value_i32 || second->payload.i32_value != 0) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    const fa_JobValue* first = fa_JobStack_peek(&job->stack, 1);
    if (!first || first->kind != fa_job_value_i32 || first->payload.i32_value != 1) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }
    if (fa_JobStack_peek(&job->stack, 2) != NULL) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return 0;
}

static int test_global_set_immutable_trap(void) {
    ByteBuffer globals = {0};
    bb_write_uleb(&globals, 1);
    bb_write_byte(&globals, VALTYPE_I32);
    bb_write_byte(&globals, 0);
    bb_write_byte(&globals, 0x41);
    bb_write_sleb32(&globals, 1);
    bb_write_byte(&globals, 0x0B);

    ByteBuffer instructions = {0};
    bb_write_byte(&instructions, 0x41);
    bb_write_sleb32(&instructions, 7);
    bb_write_byte(&instructions, 0x24);
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0x0B);

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module_with_locals(&module_bytes,
                                  bodies,
                                  sizes,
                                  NULL,
                                  NULL,
                                  1,
                                  NULL,
                                  &globals,
                                  0,
                                  0,
                                  0,
                                  0,
                                  NULL,
                                  0,
                                  NULL,
                                  0)) {
        bb_free(&globals);
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }
    bb_free(&globals);

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return status == FA_RUNTIME_ERR_TRAP ? 0 : 1;
}

static int test_global_set_type_mismatch_trap(void) {
    ByteBuffer globals = {0};
    bb_write_uleb(&globals, 1);
    bb_write_byte(&globals, VALTYPE_I32);
    bb_write_byte(&globals, 1);
    bb_write_byte(&globals, 0x41);
    bb_write_sleb32(&globals, 0);
    bb_write_byte(&globals, 0x0B);

    ByteBuffer instructions = {0};
    bb_write_byte(&instructions, 0x43);
    bb_write_f32(&instructions, 1.0f);
    bb_write_byte(&instructions, 0x24);
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0x0B);

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    ByteBuffer module_bytes = {0};
    if (!build_module_with_locals(&module_bytes,
                                  bodies,
                                  sizes,
                                  NULL,
                                  NULL,
                                  1,
                                  NULL,
                                  &globals,
                                  0,
                                  0,
                                  0,
                                  0,
                                  NULL,
                                  0,
                                  NULL,
                                  0)) {
        bb_free(&globals);
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }
    bb_free(&globals);

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return status == FA_RUNTIME_ERR_TRAP ? 0 : 1;
}

static int test_local_f32_default(void) {
    ByteBuffer locals = {0};
    bb_write_uleb(&locals, 1);
    bb_write_uleb(&locals, 1);
    bb_write_byte(&locals, VALTYPE_F32);

    ByteBuffer instructions = {0};
    bb_write_byte(&instructions, 0x20);
    bb_write_uleb(&instructions, 0);
    bb_write_byte(&instructions, 0x0B);

    const uint8_t* bodies[] = { instructions.data };
    const size_t sizes[] = { instructions.size };
    const uint8_t* locals_list[] = { locals.data };
    const size_t locals_sizes[] = { locals.size };
    ByteBuffer module_bytes = {0};
    if (!build_module_with_locals(&module_bytes,
                                  bodies,
                                  sizes,
                                  locals_list,
                                  locals_sizes,
                                  1,
                                  NULL,
                                  NULL,
                                  0,
                                  0,
                                  0,
                                  0,
                                  kResultF32,
                                  1,
                                  NULL,
                                  0)) {
        bb_free(&locals);
        cleanup_job(NULL, NULL, NULL, &module_bytes, &instructions);
        return 1;
    }
    bb_free(&locals);

    fa_Runtime* runtime = NULL;
    fa_Job* job = NULL;
    WasmModule* module = NULL;
    if (!run_job(&module_bytes, &runtime, &job, &module)) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    int status = fa_Runtime_executeJob(runtime, job, 0);
    if (status != FA_RUNTIME_OK) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    const fa_JobValue* value = fa_JobStack_peek(&job->stack, 0);
    if (!value || value->kind != fa_job_value_f32 || fabsf(value->payload.f32_value) > 0.0001f) {
        cleanup_job(runtime, job, module, &module_bytes, &instructions);
        return 1;
    }

    cleanup_job(runtime, job, module, &module_bytes, &instructions);
    return 0;
}

#define TEST_CASE(name, area, hint, fn) { name, area, hint, fn }
static const TestCase kTestCases[] = {
    TEST_CASE("test_jit_cache_dispatch", "jit", "src/fa_runtime.c (jit dispatch), src/fa_jit.c (prepared ops)", test_jit_cache_dispatch),
    TEST_CASE("test_jit_large_body_prepare_once", "jit", "src/fa_runtime.c (runtime_jit_maybe_prepare capped-body staleness)", test_jit_large_body_prepare_once),
    TEST_CASE("test_jit_bound_scalar_immediates", "jit", "src/fa_runtime.c (bound constants and local indices)", test_jit_bound_scalar_immediates),
    TEST_CASE("test_microcode_float_select", "jit", "src/fa_ops.c (microcode table)", test_microcode_float_select),
    TEST_CASE("test_microcode_register_binary", "jit", "src/fa_ops_numeric.c (typed register arithmetic)", test_microcode_register_binary),
    TEST_CASE("test_jit_sequence_scalar_parity", "jit", "src/fa_ops_sequence.c (all scalar delegates)", test_jit_sequence_scalar_parity),
    TEST_CASE("test_jit_sequence_chain", "jit", "src/fa_ops_sequence.c (serial boundaries)", test_jit_sequence_chain),
    TEST_CASE("test_jit_sequence_memory_parity", "jit", "src/fa_ops_sequence.c (serial boundaries)", test_jit_sequence_memory_parity),
    TEST_CASE("test_jit_sequence_callback_eviction", "jit", "src/fa_ops_sequence.c (serial boundaries)", test_jit_sequence_callback_eviction),
    TEST_CASE("test_jit_sequence_depth_cap", "jit", "src/fa_jit.c (resource and stack limits)", test_jit_sequence_depth_cap),
    TEST_CASE("test_jit_sequence_batch_limit", "jit", "src/fa_ops_sequence.c (batch limits)", test_jit_sequence_batch_limit),
    TEST_CASE("test_jit_sequence_control_parity", "jit", "src/fa_ops_sequence.c (control flow, calls, globals)", test_jit_sequence_control_parity),
    TEST_CASE("test_jit_sequence_control_partial_programs", "jit", "src/fa_ops_sequence.c (control flow at every program cap)", test_jit_sequence_control_partial_programs),
    TEST_CASE("test_jit_sequence_fused_binary_parity", "jit", "src/fa_ops_sequence.c (operand fusion)", test_jit_sequence_fused_binary_parity),
    TEST_CASE("test_jit_sequence_fused_load_parity", "jit", "src/fa_ops_sequence.c (load fusion)", test_jit_sequence_fused_load_parity),
    TEST_CASE("test_jit_sequence_fused_depth_cap", "jit", "src/fa_ops_sequence.c (operand fusion stack limits)", test_jit_sequence_fused_depth_cap),
    TEST_CASE("test_jit_recursion_reaches_microcode", "jit", "src/fa_runtime.c (hot function entries)", test_jit_recursion_reaches_microcode),
    TEST_CASE("test_jit_eviction_across_calls", "jit", "src/fa_runtime.c (program eviction under live frames)", test_jit_eviction_across_calls),
    TEST_CASE("test_jit_program_growth_keeps_records", "jit", "src/fa_jit.c (fa_jit_program_extend)", test_jit_program_growth_keeps_records),
    TEST_CASE("test_function_code_cache_disabled", "control", "src/fa_runtime.c (function code cache)", test_function_code_cache_disabled),
    TEST_CASE("test_host_bind_before_attach", "host-import", "src/fa_runtime.c (host binding lifetime)", test_host_bind_before_attach),
    TEST_CASE("test_jit_probe_snapshot", "jit", "src/fa_jit.c (resource and stack limits)", test_jit_probe_snapshot),
    TEST_CASE("test_jit_program_opcode_roundtrip", "jit", "src/fa_jit.c (opcode serialization)", test_jit_program_opcode_roundtrip),
    TEST_CASE("test_spill_envelope_jit_roundtrip", "offload", "src/fa_jit.c (versioned spill envelope), fa_jit_program_serialize/deserialize", test_spill_envelope_jit_roundtrip),
    TEST_CASE("test_spill_envelope_jit_real_wasm", "offload", "src/fa_jit.c (versioned spill envelope) via real wasm + live spill hook", test_spill_envelope_jit_real_wasm),
    TEST_CASE("test_host_import_call", "runtime", "src/fa_runtime.c (host imports), src/fa_wasm.c (import parsing)", test_host_import_call),
    TEST_CASE("test_imported_memory_binding", "memory", "src/fa_runtime.c (host memory imports), src/fa_ops.c (load)", test_imported_memory_binding),
    TEST_CASE("test_imported_memory_rebind_after_attach", "memory", "src/fa_runtime.c (host memory rebind propagation)", test_imported_memory_rebind_after_attach),
    TEST_CASE("test_imported_table_binding", "table", "src/fa_runtime.c (host table imports), src/fa_ops.c (table.size)", test_imported_table_binding),
    TEST_CASE("test_imported_table_rebind_after_attach", "table", "src/fa_runtime.c (host table rebind propagation)", test_imported_table_rebind_after_attach),
    TEST_CASE("test_memory_spill_load_cycles", "offload", "src/fa_runtime.c (memory spill/load hooks)", test_memory_spill_load_cycles),
    TEST_CASE("test_jit_eviction_trap_reload_cycles", "offload", "src/fa_runtime.c (jit eviction/load), trap hooks", test_jit_eviction_trap_reload_cycles),
    TEST_CASE("test_memory_grow_spill_load_roundtrip", "offload", "src/fa_runtime.c (memory grow + spill/load), fa_Runtime_loadMemory", test_memory_grow_spill_load_roundtrip),
    TEST_CASE("test_spill_envelope_memory_roundtrip", "offload", "src/fa_runtime.c (versioned memory spill envelope), fa_Runtime_serializeMemory/deserializeMemory", test_spill_envelope_memory_roundtrip),
    TEST_CASE("test_spill_envelope_table_roundtrip", "offload", "src/fa_runtime.c (versioned table spill envelope)", test_spill_envelope_table_roundtrip),
    TEST_CASE("test_spill_envelope_globals_roundtrip", "offload", "src/fa_runtime.c (versioned globals spill envelope)", test_spill_envelope_globals_roundtrip),
    TEST_CASE("test_wasm_sample_arithmetic", "wasm-sample", "wasm_samples/build/arithmetic.wasm", test_wasm_sample_arithmetic),
    TEST_CASE("test_wasm_sample_arithmetic_mul_add", "wasm-sample", "wasm_samples/build/arithmetic.wasm", test_wasm_sample_arithmetic_mul_add),
    TEST_CASE("test_wasm_sample_control_flow", "wasm-sample", "wasm_samples/build/control_flow.wasm", test_wasm_sample_control_flow),
    TEST_CASE("test_wasm_sample_control_flow_factorial", "wasm-sample", "wasm_samples/build/control_flow.wasm", test_wasm_sample_control_flow_factorial),
    TEST_CASE("test_wasm_sample_advanced_memory_mix", "wasm-sample", "wasm_samples/build/advanced_runtime.wasm", test_wasm_sample_advanced_memory_mix),
    TEST_CASE("test_wasm_sample_advanced_call_chain", "wasm-sample", "wasm_samples/build/advanced_runtime.wasm", test_wasm_sample_advanced_call_chain),
    TEST_CASE("test_wasm_sample_typed_add_i32", "wasm-sample", "wasm_samples/build/typed_values.wasm", test_wasm_sample_typed_add_i32),
    TEST_CASE("test_wasm_sample_typed_sum_to_n", "wasm-sample", "wasm_samples/build/typed_values.wasm", test_wasm_sample_typed_sum_to_n),
    TEST_CASE("test_wasm_sample_typed_scale_i64", "wasm-sample", "wasm_samples/build/typed_values.wasm", test_wasm_sample_typed_scale_i64),
    TEST_CASE("test_wasm_sample_float_poly", "wasm-sample", "wasm_samples/build/floating_point.wasm", test_wasm_sample_float_poly),
    TEST_CASE("test_wasm_sample_float_hypot", "wasm-sample", "wasm_samples/build/floating_point.wasm", test_wasm_sample_float_hypot),
    TEST_CASE("test_wasm_sample_float_lerp", "wasm-sample", "wasm_samples/build/floating_point.wasm", test_wasm_sample_float_lerp),
    TEST_CASE("test_wasm_sample_float_round", "wasm-sample", "wasm_samples/build/floating_point.wasm", test_wasm_sample_float_round),
    TEST_CASE("test_wasm_sample_float_series", "wasm-sample", "wasm_samples/build/floating_point.wasm", test_wasm_sample_float_series),
    TEST_CASE("test_wasm_sample_dispatch_mul", "wasm-sample", "wasm_samples/build/indirect_dispatch.wasm", test_wasm_sample_dispatch_mul),
    TEST_CASE("test_wasm_sample_dispatch_fold", "wasm-sample", "wasm_samples/build/indirect_dispatch.wasm", test_wasm_sample_dispatch_fold),
    TEST_CASE("test_wasm_sample_classify_brtable", "wasm-sample", "wasm_samples/build/indirect_dispatch.wasm", test_wasm_sample_classify_brtable),
    TEST_CASE("test_wasm_sample_classify_default", "wasm-sample", "wasm_samples/build/indirect_dispatch.wasm", test_wasm_sample_classify_default),
    TEST_CASE("test_wasm_sample_sort_checksum", "wasm-sample", "wasm_samples/build/memory_ops.wasm", test_wasm_sample_sort_checksum),
    TEST_CASE("test_wasm_sample_buffer_pipeline", "wasm-sample", "wasm_samples/build/memory_ops.wasm", test_wasm_sample_buffer_pipeline),
    TEST_CASE("test_wasm_sample_table_lookup", "wasm-sample", "wasm_samples/build/memory_ops.wasm", test_wasm_sample_table_lookup),
    TEST_CASE("test_wasm_sample_signed_divrem", "wasm-sample", "wasm_samples/build/integer_ops.wasm", test_wasm_sample_signed_divrem),
    TEST_CASE("test_wasm_sample_i32_bit_mix", "wasm-sample", "wasm_samples/build/integer_ops.wasm", test_wasm_sample_i32_bit_mix),
    TEST_CASE("test_wasm_sample_i64_bit_mix", "wasm-sample", "wasm_samples/build/integer_ops.wasm", test_wasm_sample_i64_bit_mix),
    TEST_CASE("test_wasm_sample_nested_calls", "wasm-sample", "wasm_samples/build/integer_ops.wasm", test_wasm_sample_nested_calls),
    TEST_CASE("test_wasm_sample_stats_mean", "wasm-sample", "wasm_samples/build/stats_suite.wasm", test_wasm_sample_stats_mean),
    TEST_CASE("test_wasm_sample_stats_variance", "wasm-sample", "wasm_samples/build/stats_suite.wasm", test_wasm_sample_stats_variance),
    TEST_CASE("test_wasm_sample_stats_linreg_slope", "wasm-sample", "wasm_samples/build/stats_suite.wasm", test_wasm_sample_stats_linreg_slope),
    TEST_CASE("test_wasm_sample_stats_pearson_r", "wasm-sample", "wasm_samples/build/stats_suite.wasm", test_wasm_sample_stats_pearson_r),
    TEST_CASE("test_wasm_sample_stats_monte_carlo_pi", "wasm-sample", "wasm_samples/build/stats_suite.wasm", test_wasm_sample_stats_monte_carlo_pi),
    TEST_CASE("test_wasm_sample_stats_prime_count", "wasm-sample", "wasm_samples/build/stats_suite.wasm", test_wasm_sample_stats_prime_count),
    TEST_CASE("test_wasm_sample_stats_matrix_checksum", "wasm-sample", "wasm_samples/build/stats_suite.wasm", test_wasm_sample_stats_matrix_checksum),
    TEST_CASE("test_wasm_sample_stats_pipeline", "wasm-sample", "wasm_samples/build/stats_suite.wasm", test_wasm_sample_stats_pipeline),
    TEST_CASE("test_wasm_sample_calls_fib", "wasm-sample", "wasm_samples/src/call_suite.c|.rs (recursion)", test_wasm_sample_calls_fib),
    TEST_CASE("test_wasm_sample_calls_gcd_sum", "wasm-sample", "wasm_samples/src/call_suite.c|.rs (calls in a loop)", test_wasm_sample_calls_gcd_sum),
    TEST_CASE("test_wasm_sample_calls_quicksort", "wasm-sample", "wasm_samples/src/call_suite.c|.rs (recursion over memory)", test_wasm_sample_calls_quicksort),
    TEST_CASE("test_wasm_sample_calls_dispatch", "wasm-sample", "wasm_samples/src/call_suite.c|.rs (call_indirect in a loop)", test_wasm_sample_calls_dispatch),
    TEST_CASE("test_job_register_forwarding_window", "job-window", "src/fa_job.c (hybrid operand window + contiguous spill)", test_job_register_forwarding_window),
    TEST_CASE("test_job_stack_depth_limit", "job-window", "src/fa_job.c (bounded operand depth)", test_job_stack_depth_limit),
    TEST_CASE("test_job_register_backend_ordering", "job-window", "src/fa_job.c (fixed/window spill ordering)", test_job_register_backend_ordering),
    TEST_CASE("test_job_immediate_window_bounds", "job-window", "src/fa_job.c (allocation-free decoded-immediate window)", test_job_immediate_window_bounds),
    TEST_CASE("test_stack_arithmetic", "arith", "src/fa_ops.c (integer ops)", test_stack_arithmetic),
    TEST_CASE("test_div_by_zero_trap", "arith", "src/fa_ops.c (div traps)", test_div_by_zero_trap),
    TEST_CASE("test_multi_value_return", "control", "src/fa_runtime.c (multi-value returns)", test_multi_value_return),
    TEST_CASE("test_call_depth_trap", "control", "src/fa_runtime.c (call depth)", test_call_depth_trap),
    TEST_CASE("test_function_trap_allow", "trap", "src/fa_runtime.c (function trap hooks)", test_function_trap_allow),
    TEST_CASE("test_function_trap_block", "trap", "src/fa_runtime.c (function trap hooks)", test_function_trap_block),
    TEST_CASE("test_memory_oob_trap", "memory", "src/fa_ops.c (load/store), src/fa_runtime.c (bounds)", test_memory_oob_trap),
    TEST_CASE("test_memory_grow_failure", "memory", "src/fa_ops.c (memory.grow), src/fa_runtime.c (grow)", test_memory_grow_failure),
    TEST_CASE("test_memory64_grow_size", "memory64", "src/fa_ops.c (memory.grow), src/fa_runtime.c (grow)", test_memory64_grow_size),
    TEST_CASE("test_multi_memory_memarg", "memory", "src/fa_runtime.c (memarg decode), src/fa_ops.c (load/store)", test_multi_memory_memarg),
    TEST_CASE("test_bulk_memory_copy_fill", "bulk-memory", "src/fa_ops.c (op_bulk_memory)", test_bulk_memory_copy_fill),
    TEST_CASE("test_data_segment_init", "bulk-memory", "src/fa_ops.c (memory.init), src/fa_runtime.c (segments)", test_data_segment_init),
    TEST_CASE("test_data_segment_active", "bulk-memory", "src/fa_runtime.c (segments init)", test_data_segment_active),
    TEST_CASE("test_data_drop_trap", "bulk-memory", "src/fa_ops.c (data.drop)", test_data_drop_trap),
    TEST_CASE("test_table_init_copy", "table", "src/fa_ops.c (table.init/copy), src/fa_runtime.c (tables)", test_table_init_copy),
    TEST_CASE("test_table_fill_size", "table", "src/fa_ops.c (table.fill/size)", test_table_fill_size),
    TEST_CASE("test_externref_table_active_null_elem_expr", "table", "src/fa_wasm.c (element expr parsing), src/fa_runtime.c (segment init)", test_externref_table_active_null_elem_expr),
    TEST_CASE("test_table_init_global_get_element_expr", "table", "src/fa_wasm.c (element expr global.get), src/fa_ops.c (table.init)", test_table_init_global_get_element_expr),
    TEST_CASE("test_call_indirect_basic", "call-indirect", "src/fa_runtime.c (decode+dispatch), src/fa_ops.c (call_indirect)", test_call_indirect_basic),
    TEST_CASE("test_call_indirect_function_zero", "call-indirect", "src/fa_ops.c (funcref decode), src/fa_runtime.c (dispatch)", test_call_indirect_function_zero),
    TEST_CASE("test_call_indirect_null_trap", "call-indirect", "src/fa_ops.c (table lookup trap)", test_call_indirect_null_trap),
    TEST_CASE("test_call_indirect_type_mismatch_trap", "call-indirect", "src/fa_ops.c (signature validation)", test_call_indirect_type_mismatch_trap),
    TEST_CASE("test_elem_drop_trap", "table", "src/fa_ops.c (elem.drop)", test_elem_drop_trap),
    TEST_CASE("test_table_grow", "table", "src/fa_ops.c (table.grow)", test_table_grow),
    TEST_CASE("test_simd_v128_const", "simd", "src/fa_runtime.c (simd decode), src/fa_ops.c (op_simd)", test_simd_v128_const),
    TEST_CASE("test_simd_i32x4_splat", "simd", "src/fa_ops.c (op_simd splat)", test_simd_i32x4_splat),
    TEST_CASE("test_simd_v128_load_store", "simd", "src/fa_runtime.c (simd memarg), src/fa_ops.c (op_simd)", test_simd_v128_load_store),
    TEST_CASE("test_simd_i8x16_add", "simd", "src/fa_ops.c (i8x16.add)", test_simd_i8x16_add),
    TEST_CASE("test_simd_i8x16_replace_extract", "simd", "src/fa_ops.c (lane ops)", test_simd_i8x16_replace_extract),
    TEST_CASE("test_simd_trunc_sat_f32x4", "simd", "src/fa_ops.c (trunc sat)", test_simd_trunc_sat_f32x4),
    TEST_CASE("test_trunc_trap_boundaries", "convert", "src/fa_ops_helpers.c (trunc_f64_to_i32/i64 limits)", test_trunc_trap_boundaries),
    TEST_CASE("test_trunc_sat_f64_i32_saturation", "convert", "src/fa_ops.c (scalar trunc_sat 0xFC 0x00-0x07)", test_trunc_sat_f64_i32_saturation),
    TEST_CASE("test_simd_v128_bitwise_xor", "simd", "src/fa_ops.c (op_simd_bitwise)", test_simd_v128_bitwise_xor),
    TEST_CASE("test_simd_i16x8_add", "simd", "src/fa_ops.c (op_simd_i16x8)", test_simd_i16x8_add),
    TEST_CASE("test_simd_i64x2_add", "simd", "src/fa_ops.c (op_simd_i64x2)", test_simd_i64x2_add),
    TEST_CASE("test_simd_i32x4_eq", "simd", "src/fa_ops.c (op_simd_cmp)", test_simd_i32x4_eq),
    TEST_CASE("test_simd_i32x4_mul", "simd", "src/fa_ops.c (op_simd_i32x4)", test_simd_i32x4_mul),
    TEST_CASE("test_simd_f32x4_add", "simd", "src/fa_ops.c (op_simd_f32x4)", test_simd_f32x4_add),
    TEST_CASE("test_simd_f32x4_relaxed_min", "simd", "src/fa_ops.c (op_simd_relaxed)", test_simd_f32x4_relaxed_min),
    TEST_CASE("test_simd_v128_load32_lane", "simd", "src/fa_ops.c (op_simd_memlane load)", test_simd_v128_load32_lane),
    TEST_CASE("test_simd_multi_memory_load32_lane", "simd", "src/fa_runtime.c (five-entry SIMD memarg forwarding)", test_simd_multi_memory_load32_lane),
    TEST_CASE("test_simd_v128_store32_lane", "simd", "src/fa_ops.c (op_simd_memlane store)", test_simd_v128_store32_lane),
    TEST_CASE("test_simd_f64x2_add", "simd", "src/fa_ops.c (op_simd_f64x2)", test_simd_f64x2_add),
    TEST_CASE("test_i32_clz", "arith", "src/fa_ops.c (i32 clz)", test_i32_clz),
    TEST_CASE("test_f32_abs", "arith", "src/fa_ops.c (f32 abs)", test_f32_abs),
    TEST_CASE("test_local_get_set", "locals", "src/fa_ops.c (local.get/set)", test_local_get_set),
    TEST_CASE("test_local_tee", "locals", "src/fa_ops.c (local.tee)", test_local_tee),
    TEST_CASE("test_br_if_stack_effect", "control", "src/fa_runtime.c (control stack)", test_br_if_stack_effect),
    TEST_CASE("test_i64_add", "arith", "src/fa_ops.c (i64 add)", test_i64_add),
    TEST_CASE("test_f64_mul", "arith", "src/fa_ops.c (f64 mul)", test_f64_mul),
    TEST_CASE("test_trunc_f32_nan_trap", "conversion", "src/fa_ops.c (trunc f32->i)", test_trunc_f32_nan_trap),
    TEST_CASE("test_trunc_f32_overflow_trap", "conversion", "src/fa_ops.c (trunc f32->i)", test_trunc_f32_overflow_trap),
    TEST_CASE("test_trunc_f64_overflow_trap", "conversion", "src/fa_ops.c (trunc f64->i)", test_trunc_f64_overflow_trap),
    TEST_CASE("test_if_else_false", "control", "src/fa_runtime.c (if/else)", test_if_else_false),
    TEST_CASE("test_block_result_br", "control", "src/fa_runtime.c (block results)", test_block_result_br),
    TEST_CASE("test_block_result_arity_trap", "control", "src/fa_runtime.c (arity checks)", test_block_result_arity_trap),
    TEST_CASE("test_br_to_end", "control", "src/fa_runtime.c (br)", test_br_to_end),
    TEST_CASE("test_br_table_branch", "control", "src/fa_runtime.c (br_table)", test_br_table_branch),
    TEST_CASE("test_loop_label_result", "control", "src/fa_runtime.c (loop label types)", test_loop_label_result),
    TEST_CASE("test_loop_label_type_mismatch_trap", "control", "src/fa_runtime.c (loop label types)", test_loop_label_type_mismatch_trap),
    TEST_CASE("test_ref_ops_basic", "refs", "src/fa_runtime.c (decode), src/fa_ops.c (ref ops)", test_ref_ops_basic),
    TEST_CASE("test_global_get_set", "globals", "src/fa_ops.c (global.get/set)", test_global_get_set),
    TEST_CASE("test_global_get_initializer", "globals", "src/fa_runtime.c (global init)", test_global_get_initializer),
    TEST_CASE("test_global_reference_initializers", "globals", "src/fa_wasm.c (ref.null/ref.func initializers)", test_global_reference_initializers),
    TEST_CASE("test_global_import_initializer", "globals", "src/fa_runtime.c (imported globals)", test_global_import_initializer),
    TEST_CASE("test_global_set_immutable_trap", "globals", "src/fa_ops.c (global.set)", test_global_set_immutable_trap),
    TEST_CASE("test_global_set_type_mismatch_trap", "globals", "src/fa_ops.c (global.set type check)", test_global_set_type_mismatch_trap),
    TEST_CASE("test_local_f32_default", "locals", "src/fa_runtime.c (locals init)", test_local_f32_default),
};
#undef TEST_CASE

static int test_matches_filter(const TestCase* test, const char* filter) {
    if (!test) {
        return 0;
    }
    if (!filter || filter[0] == '\0') {
        return 1;
    }
    if (strstr(test->name, filter)) {
        return 1;
    }
    if (test->area && strstr(test->area, filter)) {
        return 1;
    }
    if (test->hint && strstr(test->hint, filter)) {
        return 1;
    }
    return 0;
}

static void print_usage(const char* exe) {
    const char* name = (exe && exe[0] != '\0') ? exe : "fayasm_test_main";
    printf("Usage: %s [options] [filter]\n", name);
    printf("  --list               List tests with area and hint\n");
    printf("  --jit-prescan        Enable JIT prescan\n");
    printf("  --jit-prescan-force  Force JIT prescan at runtime\n");
    printf("  filter               Substring match on name, area, or hint\n");
}

static void list_tests(void) {
    const size_t count = sizeof(kTestCases) / sizeof(kTestCases[0]);
    for (size_t i = 0; i < count; ++i) {
        const TestCase* test = &kTestCases[i];
        printf("%-32s %-14s %s\n",
               test->name,
               test->area ? test->area : "-",
               test->hint ? test->hint : "-");
    }
}

static int run_tests(const char* filter) {
    const size_t count = sizeof(kTestCases) / sizeof(kTestCases[0]);
    size_t ran = 0;
    size_t skipped = 0;
    int failures = 0;

    for (size_t i = 0; i < count; ++i) {
        const TestCase* test = &kTestCases[i];
        if (!test_matches_filter(test, filter)) {
            skipped++;
            continue;
        }
        ran++;
        if (test->fn() != 0) {
            printf("FAIL: %s [%s] %s\n",
                   test->name,
                   test->area ? test->area : "-",
                   test->hint ? test->hint : "-");
            failures++;
        }
    }

    if (ran == 0) {
        printf("No tests matched filter: %s\n", filter ? filter : "(null)");
        return 1;
    }

    if (failures == 0) {
        printf("All tests passed. Ran %zu", ran);
    } else {
        printf("%d test(s) failed. Ran %zu", failures, ran);
    }
    if (skipped > 0) {
        printf(" (skipped %zu)", skipped);
    }
    printf(".\n");
    return failures ? 1 : 0;
}

int main(int argc, char** argv) {
    const char* filter = NULL;
    int list_only = 0;
    for (int i = 1; i < argc; ++i) {
        const char* arg = argv[i];
        if (strcmp(arg, "--list") == 0) {
            list_only = 1;
            continue;
        }
        if (strcmp(arg, "--help") == 0 || strcmp(arg, "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        }
        if (strcmp(arg, "--jit-prescan") == 0) {
            test_set_env("FAYASM_JIT_PRESCAN", "1");
            continue;
        }
        if (strcmp(arg, "--jit-prescan-force") == 0) {
            test_set_env("FAYASM_JIT_PRESCAN_FORCE", "1");
            continue;
        }
        filter = arg;
    }
    if (list_only) {
        list_tests();
        return 0;
    }
    return run_tests(filter);
}
