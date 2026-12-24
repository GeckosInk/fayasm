/* Walks structured control flow through the public stream API: matching else/end
 * bytes must be found by decoding immediates, because the same byte values also
 * appear inside constants, labels, and branch tables. */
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

static const uint8_t kModule[] = {
    0x00,'a','s','m', 1,0,0,0,
    1,6, 1,0x60,1,0x7F,1,0x7F,
    3,2, 1,0,
    10,45, 1, 43, 0,
    0x20,0x00,                         /*  1 local.get 0 */
    0x04,0x7F,                         /*  3 if (result i32) */
    0x41,0x0B,                         /*  5   i32.const 11: looks like end */
    0x02,0x40,                         /*  7   block */
    0x03,0x40,                         /*  9     loop */
    0x20,0x00,                         /* 11       local.get 0 */
    0x0E,0x03,0x00,0x01,0x00,0x01,     /* 13       br_table 0 1 0 1 */
    0x0B,                              /* 19     end */
    0x0B,                              /* 20   end */
    0x41,0x8B,0x85,0x04,               /* 21   i32.const with 0x0B/0x05 payload bits */
    0x6A,                              /* 25   i32.add */
    0x05,                              /* 26 else */
    0x20,0x00,                         /* 27   local.get 0 */
    0x04,0x40,                         /* 29   if */
    0x0C,0x00,                         /* 31     br 0 */
    0x05,                              /* 33   else */
    0x01,                              /* 34     nop */
    0x0B,                              /* 35   end */
    0x41,0x05,                         /* 36   i32.const 5: looks like else */
    0x0B,                              /* 38 end */
    0x41,0x01,                         /* 39 i32.const 1 */
    0x6A,                              /* 41 i32.add */
    0x0B                               /* 42 end */
};

/* Skips the immediates of the opcode just read. */
static int skip_immediates(WasmInstructionStream* stream, uint8_t opcode) {
    uint32_t value = 0, count = 0;
    int32_t signed_value = 0;
    switch (opcode) {
        case 0x02: case 0x03: case 0x04: case 0x41:
            return wasm_instruction_stream_read_sleb128(stream, &signed_value, &count);
        case 0x0C: case 0x0D: case 0x20: case 0x21: case 0x22:
            return wasm_instruction_stream_read_uleb128(stream, &value, &count);
        case 0x0E: {
            uint32_t targets = 0;
            if (wasm_instruction_stream_read_uleb128(stream, &targets, &count) != 0) return -1;
            for (uint32_t i = 0; i <= targets; ++i) {
                if (wasm_instruction_stream_read_uleb128(stream, &value, &count) != 0) return -1;
            }
            return 0;
        }
        default:
            return 0;
    }
}

/* From a block's first instruction, finds its else (0 if none) and end. */
static int find_block_end(WasmInstructionStream* stream, uint32_t body_pc, uint32_t* else_pc, uint32_t* end_pc) {
    uint32_t depth = 1;
    *else_pc = 0;
    *end_pc = 0;
    if (wasm_instruction_stream_set_pc(stream, body_pc) != 0) return -1;
    for (;;) {
        uint8_t opcode = 0;
        const uint32_t pc = wasm_instruction_stream_get_pc_offset(stream);
        if (wasm_instruction_stream_read_byte(stream, &opcode) != 0 || skip_immediates(stream, opcode) != 0) return -1;
        if (opcode >= 0x02 && opcode <= 0x04) {
            depth++;
        } else if (opcode == 0x05 && depth == 1) {
            *else_pc = pc;
        } else if (opcode == 0x0B && --depth == 0) {
            *end_pc = pc;
            return 0;
        }
    }
}

int main(void) {
    WasmModule* module = wasm_module_init_from_memory(kModule, sizeof(kModule));
    CHECK(module != NULL);
    if (!module) return 1;
    CHECK(wasm_load_header(module) == 0 && wasm_scan_sections(module) == 0 &&
          wasm_load_types(module) == 0 && wasm_load_functions(module) == 0);
    WasmInstructionStream* stream = wasm_instruction_stream_init(module);
    CHECK(stream != NULL && wasm_instruction_stream_load_function(stream, 0) == 0);
    if (stream && stream->is_loaded) {
        static const struct { uint32_t body, else_pc, end_pc; } blocks[] = {
            {5, 26, 38}, {9, 0, 20}, {11, 0, 19}, {31, 33, 35}, {1, 0, 42}};
        for (size_t i = 0; i < sizeof(blocks) / sizeof(blocks[0]); ++i) {
            uint32_t else_pc = UINT32_MAX, end_pc = UINT32_MAX;
            CHECK(find_block_end(stream, blocks[i].body, &else_pc, &end_pc) == 0);
            CHECK(else_pc == blocks[i].else_pc && end_pc == blocks[i].end_pc);
        }
        /* Starting past the last end runs off the body instead of looping. */
        uint32_t else_pc = 0, end_pc = 0;
        stream->function_bytecode[42] = 0x01;
        CHECK(find_block_end(stream, 39, &else_pc, &end_pc) == -1);
    }
    wasm_instruction_stream_free(stream);
    wasm_module_free(module);
    printf("%s\n", g_failures ? "Stream branch tests failed." : "Stream branch tests passed.");
    return g_failures ? 1 : 0;
}
