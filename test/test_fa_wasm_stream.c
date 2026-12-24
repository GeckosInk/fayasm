/* Instruction-stream cursor, LEB128, and address-mapping tests. Built as its own
 * executable because it needs only the parser and stream API. */
#include "fa_wasm.h"
#include "fa_wasm_stream.h"

#include <stdint.h>
#include <stdio.h>

static int g_failures = 0;
#define CHECK(condition) \
    do { \
        if (!(condition)) { \
            fprintf(stderr, "FAIL: %s:%d: %s\n", __FILE__, __LINE__, #condition); \
            g_failures++; \
        } \
    } while (0)

/* Two ()->() functions. Function 0 is only read as LEB128 data, never run. */
static const uint8_t kModule[] = {
    0x00,'a','s','m', 1,0,0,0,
    1,4, 1,0x60,0,0,
    3,3, 2,0,0,
    10,37, 2,
    /* function 0: unsigned cases */
    29, 0,
    0x00,                          /* 0 */
    0x7F,                          /* 127 */
    0xE5,0x8E,0x26,                /* 624485 */
    0x80,0x00,                     /* padded zero */
    0xFF,0xFF,0xFF,0xFF,0x0F,      /* UINT32_MAX */
    0xFF,0xFF,0xFF,0xFF,0x1F,      /* bit 32 set */
    0x80,0x80,0x80,0x80,0x80,0x00, /* six bytes */
    0x01,0x01,0x01,0x01,
    0x80,                          /* truncated at the end of the body */
    /* function 1 */
    5, 0, 0x01, 0x41,0x2A, 0x0B
};

static WasmModule* open_module(void) {
    WasmModule* module = wasm_module_init_from_memory(kModule, sizeof(kModule));
    if (module && (wasm_load_header(module) != 0 || wasm_scan_sections(module) != 0 ||
                   wasm_load_types(module) != 0 || wasm_load_functions(module) != 0)) {
        wasm_module_free(module);
        module = NULL;
    }
    return module;
}

static void test_cursor(WasmModule* module) {
    uint8_t byte = 0;
    uint32_t value = 0, count = 0;
    CHECK(wasm_instruction_stream_init(NULL) == NULL);
    WasmInstructionStream* stream = wasm_instruction_stream_init(module);
    CHECK(stream != NULL);
    if (!stream) return;

    /* Nothing loaded: every accessor reports that instead of reading. */
    CHECK(wasm_instruction_stream_get_current_function_idx(stream) == UINT32_MAX);
    CHECK(wasm_instruction_stream_get_global_pc_offset(stream) == (off_t)-1);
    CHECK(wasm_instruction_stream_peek_opcode(stream) == 0xFF);
    CHECK(wasm_instruction_stream_read_byte(stream, &byte) == -1);
    CHECK(wasm_instruction_stream_advance_pc(stream, 0) == -1);
    CHECK(wasm_instruction_stream_set_pc(stream, 0) == -1);
    CHECK(wasm_instruction_stream_read_uleb128(stream, &value, &count) == -1);
    CHECK(wasm_instruction_stream_load_function(stream, 2) == -1);

    CHECK(wasm_instruction_stream_load_function(stream, 1) == 0);
    CHECK(wasm_instruction_stream_get_current_function_idx(stream) == 1);
    CHECK(stream->bytecode_size == module->functions[1].body_size);
    CHECK(wasm_instruction_stream_peek_opcode(stream) == 0); /* locals count */
    CHECK(wasm_instruction_stream_read_byte(stream, &byte) == 0 && byte == 0);
    CHECK(wasm_instruction_stream_read_byte(stream, &byte) == 0 && byte == 0x01);
    CHECK(wasm_instruction_stream_get_pc_offset(stream) == 2);

    /* Bounds, including a distance that would wrap the 32-bit PC. */
    CHECK(wasm_instruction_stream_advance_pc(stream, UINT32_MAX) == -1);
    CHECK(wasm_instruction_stream_advance_pc(stream, 4) == -1);
    CHECK(wasm_instruction_stream_get_pc_offset(stream) == 2);
    CHECK(wasm_instruction_stream_advance_pc(stream, 3) == 0);
    CHECK(wasm_instruction_stream_read_byte(stream, &byte) == -1);
    CHECK(wasm_instruction_stream_set_pc(stream, 5) == -1);
    CHECK(wasm_instruction_stream_set_pc(stream, 4) == 0);
    CHECK(wasm_instruction_stream_peek_opcode(stream) == 0x0B);

    /* Reloading rewinds; switching replaces the body. */
    CHECK(wasm_instruction_stream_load_function(stream, 1) == 0);
    CHECK(wasm_instruction_stream_get_pc_offset(stream) == 0);
    CHECK(wasm_instruction_stream_load_function(stream, 0) == 0);
    CHECK(stream->bytecode_size == module->functions[0].body_size);
    wasm_instruction_stream_unload_current_function(stream);
    CHECK(wasm_instruction_stream_get_current_function_idx(stream) == UINT32_MAX);
    wasm_instruction_stream_free(stream);
    wasm_instruction_stream_free(NULL);
}

static void test_leb128(WasmModule* module) {
    static const struct { uint32_t pc, bytes, unsigned_value; int32_t signed_value; } valid[] = {
        {1, 1, 0, 0}, {2, 1, 127, -1}, {3, 3, 624485, 624485}, {6, 2, 0, 0}};
    WasmInstructionStream* stream = wasm_instruction_stream_init(module);
    CHECK(stream != NULL && wasm_instruction_stream_load_function(stream, 0) == 0);
    if (!stream || !stream->is_loaded) {
        wasm_instruction_stream_free(stream);
        return;
    }
    uint32_t value = 0, count = 0;
    int32_t signed_value = 0;
    for (size_t i = 0; i < sizeof(valid) / sizeof(valid[0]); ++i) {
        CHECK(wasm_instruction_stream_set_pc(stream, valid[i].pc) == 0);
        CHECK(wasm_instruction_stream_read_uleb128(stream, &value, &count) == 0);
        CHECK(value == valid[i].unsigned_value && count == valid[i].bytes);
        CHECK(wasm_instruction_stream_get_pc_offset(stream) == valid[i].pc + valid[i].bytes);
        CHECK(wasm_instruction_stream_set_pc(stream, valid[i].pc) == 0);
        CHECK(wasm_instruction_stream_read_sleb128(stream, &signed_value, &count) == 0);
        CHECK(signed_value == valid[i].signed_value && count == valid[i].bytes);
    }
    CHECK(wasm_instruction_stream_set_pc(stream, 8) == 0);
    CHECK(wasm_instruction_stream_read_uleb128(stream, &value, &count) == 0);
    CHECK(value == UINT32_MAX && count == 5);

    /* Overflow (13), too long (18), truncated (28): PC and value are kept. */
    static const uint32_t malformed[] = {13, 18, 28};
    for (size_t i = 0; i < sizeof(malformed) / sizeof(malformed[0]); ++i) {
        value = 1234;
        signed_value = -1234;
        CHECK(wasm_instruction_stream_set_pc(stream, malformed[i]) == 0);
        CHECK(wasm_instruction_stream_read_uleb128(stream, &value, &count) == -1);
        CHECK(value == 1234 && count == 0);
        CHECK(wasm_instruction_stream_read_sleb128(stream, &signed_value, &count) == -1);
        CHECK(signed_value == -1234 && count == 0);
        CHECK(wasm_instruction_stream_get_pc_offset(stream) == malformed[i]);
    }

    /* Signed extremes: patch the loaded copy, which the stream owns. */
    static const uint8_t minimum[] = {0x80,0x80,0x80,0x80,0x78}, maximum[] = {0xFF,0xFF,0xFF,0xFF,0x07};
    static const uint8_t overflow[] = {0x80,0x80,0x80,0x80,0x70};
    for (size_t i = 0; i < 5; ++i) stream->function_bytecode[1 + i] = minimum[i];
    CHECK(wasm_instruction_stream_set_pc(stream, 1) == 0);
    CHECK(wasm_instruction_stream_read_sleb128(stream, &signed_value, &count) == 0 && signed_value == INT32_MIN);
    for (size_t i = 0; i < 5; ++i) stream->function_bytecode[1 + i] = maximum[i];
    CHECK(wasm_instruction_stream_set_pc(stream, 1) == 0);
    CHECK(wasm_instruction_stream_read_sleb128(stream, &signed_value, &count) == 0 && signed_value == INT32_MAX);
    for (size_t i = 0; i < 5; ++i) stream->function_bytecode[1 + i] = overflow[i];
    CHECK(wasm_instruction_stream_set_pc(stream, 1) == 0);
    CHECK(wasm_instruction_stream_read_sleb128(stream, &signed_value, &count) == -1);
    wasm_instruction_stream_free(stream);
}

static void test_address_mapping(WasmModule* module) {
    uint32_t function = UINT32_MAX, offset = UINT32_MAX;
    WasmInstructionStream* stream = wasm_instruction_stream_init(module);
    CHECK(stream != NULL);
    for (uint32_t i = 0; stream && i < module->num_functions; ++i) {
        const off_t base = module->functions[i].body_offset;
        CHECK(wasm_instruction_stream_load_function(stream, i) == 0);
        CHECK(wasm_instruction_stream_set_pc(stream, 3) == 0);
        const off_t global = wasm_instruction_stream_get_global_pc_offset(stream);
        CHECK(global == base + 3 && kModule[global] == wasm_instruction_stream_peek_opcode(stream));
        CHECK(wasm_get_function_details_from_global_offset(module, global, &function, &offset) == 0);
        CHECK(function == i && offset == 3);
    }
    CHECK(wasm_get_function_details_from_global_offset(module, module->functions[0].body_offset - 1, &function, &offset) == -1);
    CHECK(wasm_get_function_details_from_global_offset(module, (off_t)sizeof(kModule), &function, &offset) == -1);
    wasm_instruction_stream_free(stream);
}

int main(void) {
    WasmModule* module = open_module();
    CHECK(module != NULL && module->num_functions == 2);
    if (module) {
        test_cursor(module);
        test_leb128(module);
        test_address_mapping(module);
        wasm_module_free(module);
    }
    printf("%s\n", g_failures ? "Stream tests failed." : "Stream tests passed.");
    return g_failures ? 1 : 0;
}
