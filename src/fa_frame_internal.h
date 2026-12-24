#pragma once
#include "fa_runtime.h"

/* Call/control frame layout shared by the runtime loop (src/fa_runtime.c) and
 * the serial executor (src/fa_ops_sequence.c). Private: not part of the ABI. */

typedef enum {
    FA_CONTROL_BLOCK = 0,
    FA_CONTROL_LOOP,
    FA_CONTROL_IF
} fa_RuntimeControlType;

/* Static description of one block/loop/if, resolved once per function. Type
 * lists are borrowed from the module or from a static single-type table, so
 * entering a block neither rescans the body nor allocates. */
typedef struct {
    const uint32_t* param_types;
    const uint32_t* result_types;
    uint32_t param_count;
    uint32_t result_count;
    uint32_t opcode_pc;
    uint32_t body_pc;
    uint32_t else_pc; /* 0 when there is no else arm */
    uint32_t end_pc;  /* first byte after the matching end */
} fa_RuntimeBlock;

typedef struct fa_RuntimeControlFrame {
    const uint32_t* param_types;
    const uint32_t* result_types;
    uint32_t param_count;
    uint32_t result_count;
    uint32_t start_pc;
    uint32_t else_pc;
    uint32_t end_pc;
    fa_RuntimeControlType type;
    size_t stack_height;
} fa_RuntimeControlFrame;

/* Decoded per-function facts retained between calls. The body is borrowed for
 * in-memory modules and owned for disk-backed ones. blocks is sorted by
 * opcode_pc; without blocks_valid the runtime resolves blocks on demand. */
typedef struct fa_RuntimeFunctionCode {
    const uint8_t* body;
    uint8_t* owned_body;
    const WasmFunctionType* type;
    fa_RuntimeBlock* blocks;
    uint32_t block_count;
    uint32_t body_size;
    uint32_t code_start;
    uint32_t locals_count;
    uint32_t active_frames;
    size_t bytes;
    bool blocks_valid;
} fa_RuntimeFunctionCode;

/* locals/control_stack buffers belong to the frame slot and are reused by later
 * calls at the same depth; they are freed when the execution finishes. */
typedef struct fa_RuntimeCallFrame {
    uint32_t func_index;
    uint32_t body_size;
    uint32_t pc;
    uint32_t code_start;
    const uint8_t* body;
    fa_RuntimeFunctionCode* code;
    fa_JobValue* locals;
    uint32_t locals_count;
    uint32_t locals_capacity;
    fa_RuntimeControlFrame* control_stack;
    uint32_t control_depth;
    uint32_t control_capacity;
} fa_RuntimeCallFrame;

/* Append a label. The caller has already ensured spare capacity. */
static inline void fa_frame_control_push(fa_RuntimeCallFrame* frame,
                                         const fa_RuntimeBlock* block,
                                         fa_RuntimeControlType type,
                                         size_t stack_height) {
    fa_RuntimeControlFrame* entry = &frame->control_stack[frame->control_depth++];
    entry->param_types = block->param_types;
    entry->result_types = block->result_types;
    entry->param_count = block->param_count;
    entry->result_count = block->result_count;
    entry->start_pc = block->body_pc;
    entry->else_pc = block->else_pc;
    entry->end_pc = block->end_pc;
    entry->type = type;
    entry->stack_height = stack_height;
}

/* A label's arity is its parameters for a loop (the branch re-enters it) and
 * its results otherwise, even when a parameterless loop produces results. */
static inline void fa_frame_label_types(const fa_RuntimeControlFrame* label,
                                        const uint32_t** types_out,
                                        uint32_t* count_out) {
    const bool loop = label->type == FA_CONTROL_LOOP;
    *types_out = loop ? label->param_types : label->result_types;
    *count_out = loop ? label->param_count : label->result_count;
}
