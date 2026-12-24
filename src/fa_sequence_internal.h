#pragma once
#include "fa_jit.h"

struct fa_RuntimeCallFrame;

/* Preparation-only bridge; not part of the public opcode API. */
fa_SequenceOperation fa_ops_sequence_operation(uint8_t opcode);
void fa_ops_sequence_bind(fa_JitPreparedOp* op);

/* Defined C conversion for floats of any value (see fa_ops_helpers.c). */
u64 trunc_sat_f64_to_i64(double value, bool is_signed);

/* Append records for opcodes[program->count .. opcode_count) while keeping the
 * records already bound. Growing storage moves records, so cached links are
 * dropped and resolve again; capacity is the storage to reserve if it grows. */
bool fa_jit_program_extend(fa_JitProgram* program, const uint8_t* opcodes,
                           size_t opcode_count, size_t capacity);

/* Static operands of a bound parameterless block/loop/if, stored in the
 * record's immediate bytes. result_types is module-owned or static, never frame
 * state. Blocks that take parameters stay with the common decoder. */
typedef struct {
    const uint32_t* result_types;
    uint32_t result_count;
    uint32_t else_pc;
    uint32_t end_pc;
} fa_SequenceBlock;

typedef struct {
    uint32_t labels_pc;
    uint32_t count; /* labels before the default */
} fa_SequenceBranchTable;

typedef enum {
    FA_SEQUENCE_CONTINUE = 0, /* batch limit, or a delegate that must stop */
    FA_SEQUENCE_DISPATCH,     /* next instruction needs the common decoder */
    FA_SEQUENCE_CALL,         /* call_target is ready; arguments are public */
    FA_SEQUENCE_RETURN        /* results are public; pop the call frame */
} fa_SequenceExit;

typedef struct {
    fa_JitProgram* program;
    const int32_t* pc_to_index;
    size_t map_size;
    struct fa_Runtime* runtime;
    fa_Job* job;
    /* Without a frame, control flow and calls exit through DISPATCH. */
    struct fa_RuntimeCallFrame* frame;
    /* Changes whenever prepared storage is released or moved. NULL means the
     * caller cannot tell, so the run ends after any generic delegate. */
    const uint64_t* program_epoch;
    size_t limit; /* checked between records, so a fused record may overshoot */
    uint32_t pc;  /* in: first instruction; out: next instruction */
    size_t executed;
    size_t scalar_immediates;
    size_t loop_hits;
    fa_SequenceExit exit;
    uint32_t call_target;
} fa_SequenceRun;

int fa_sequence_run(fa_SequenceRun* run);
