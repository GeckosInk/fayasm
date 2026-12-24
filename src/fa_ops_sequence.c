#include "fa_ops_internal.h"
#include "fa_frame_internal.h"

/* Portable pre-stacked instruction tape. These are ordinary compiled C99
 * delegates, selected once at preparation, not an opcode switch in execution.
 * The flat temporary register bank spans a sequence; public storage is touched
 * only on demand, overflow, traps, and synchronization boundaries.
 *
 * Every delegate receives the register top and returns the new one, so the
 * operand position stays in a machine register across the tape. NULL means the
 * straight-line path ended: seq_event/seq_fail recorded the reason. Structured
 * control flow runs here too, against the call frame's control stack. */
#define SEQUENCE_REGISTERS 16U

/* Operand fusion generates four extra delegates per binary operator and one per
 * load. Small targets drop them by default to save flash. */
#ifndef FA_SEQUENCE_FUSION
#if defined(FAYASM_TARGET_EMBEDDED)
#define FA_SEQUENCE_FUSION 0
#else
#define FA_SEQUENCE_FUSION 1
#endif
#endif

typedef enum {
    SEQ_EXIT = 0, /* instruction executed; leave with status/exit */
    SEQ_JUMP,     /* instruction executed; continue at jump_pc */
    SEQ_BAIL,     /* instruction not executed; state unchanged */
    SEQ_SPLIT     /* fused record not executed; run its head alone */
} SeqEvent;

struct fa_SequenceContext {
    fa_Runtime* runtime;
    fa_Job* job;
    fa_RuntimeCallFrame* frame;
    fa_SequenceRun* run;
    fa_JobValue* locals;
    uint32_t locals_count;
    uint64_t epoch;
    fa_JobValue* limit; /* pushes below this cannot fail or allocate */
    /* Valid only after a delegate returned NULL. */
    fa_JobValue* top;
    SeqEvent event;
    int status;
    uint32_t jump_pc;
    fa_JobValue values[SEQUENCE_REGISTERS];
};
typedef struct fa_SequenceContext Seq;

#define SEQ_DELEGATE(name) \
    static fa_JobValue* name(Seq* s, const fa_JitPreparedOp* op, fa_JobValue* top)

static fa_JobValue* seq_event(Seq* s, fa_JobValue* top, SeqEvent event) {
    s->top = top;
    s->event = event;
    return NULL;
}

static fa_JobValue* seq_fail(Seq* s, fa_JobValue* top, int status) {
    s->status = status;
    return seq_event(s, top, SEQ_EXIT);
}

/* Registers may defer a push only while materializing it later is certain to
 * succeed, so depth-cap and allocation failures keep their exact timing. */
static void seq_refresh_limit(Seq* s) {
    const fa_JobStack* stack = &s->job->stack;
    size_t bound = (size_t)FA_JOB_REGISTER_WINDOW_SIZE + stack->spill_capacity;
    if (bound > FA_JOB_STACK_MAX_DEPTH) bound = FA_JOB_STACK_MAX_DEPTH;
    size_t room = stack->size < bound ? bound - stack->size : 0;
    if (room > SEQUENCE_REGISTERS) room = SEQUENCE_REGISTERS;
    s->limit = s->values + room;
}

static int seq_flush(Seq* s, const fa_JobValue* top) {
    for (const fa_JobValue* v = s->values; v < top; ++v) {
        if (!fa_JobStack_push(&s->job->stack, v)) return FA_RUNTIME_ERR_OUT_OF_MEMORY;
    }
    seq_refresh_limit(s);
    return FA_RUNTIME_OK;
}

/* Bring public operands back until exactly n registers are live. The caller
 * then uses values + n as its top. Nothing changes on failure. */
static bool seq_refill(Seq* s, const fa_JobValue* top, size_t n) {
    const size_t count = (size_t)(top - s->values);
    const size_t missing = n - count;
    if (s->job->stack.size < missing) return false;
    memmove(s->values + missing, s->values, count * sizeof(*s->values));
    for (size_t i = missing; i > 0; --i) fa_JobStack_pop(&s->job->stack, &s->values[i-1]);
    seq_refresh_limit(s);
    return true;
}
#define SEQ_NEED(n) \
    if (top < s->values + (n)) { \
        if (!seq_refill(s, top, (n))) return seq_generic(s, op, top); \
        top = s->values + (n); \
    }

static fa_JobValue* seq_push_slow(Seq* s, fa_JobValue* top, const fa_JobValue* v) {
    const size_t depth = s->job->stack.size + (size_t)(top - s->values);
    if (depth >= FA_JOB_STACK_MAX_DEPTH) return seq_fail(s, top, FA_RUNTIME_ERR_OUT_OF_MEMORY);
    const fa_JobValue value = *v;
    const int status = seq_flush(s, top);
    if (status != FA_RUNTIME_OK) return seq_fail(s, s->values, status);
    if (!fa_JobStack_push(&s->job->stack, &value))
        return seq_fail(s, s->values, FA_RUNTIME_ERR_OUT_OF_MEMORY);
    seq_refresh_limit(s);
    return s->values;
}
static inline fa_JobValue* seq_push(Seq* s, fa_JobValue* top, const fa_JobValue* v) {
    if (top >= s->limit) return seq_push_slow(s, top, v);
    *top = *v;
    return top + 1;
}

/* Synchronize everything and run the ordinary checked handler. */
static int seq_run_handler(Seq* s, const fa_JitPreparedOp* op, const fa_JobValue* top) {
    /* A memory reload/spill callback can evict this very program: copy what
     * the handler needs, and do not touch op after calling it. */
    fa_JitPreparedOp saved;
    memset(&saved, 0, sizeof(saved));
    saved.descriptor = op->descriptor;
    saved.steps = op->steps;
    saved.step_count = op->step_count;
    const int status = seq_flush(s, top);
    if (status != FA_RUNTIME_OK) return status;
    size_t offset = 0;
    for (size_t i = 0; i < op->arg_count; ++i) {
        if (!fa_JobRegWindow_push(s->job, op->immediate + offset, op->arg_sizes[i]))
            return FA_RUNTIME_ERR_TRAP;
        offset += op->arg_sizes[i];
    }
    return fa_jit_execute_prepared_op(&saved, s->runtime, s->job);
}

SEQ_DELEGATE(seq_generic) {
    const int status = seq_run_handler(s, op, top);
    /* Continue only when the caller can prove the program is still resident. */
    if (status != FA_RUNTIME_OK || s->job->reg_count ||
        !s->run->program_epoch || *s->run->program_epoch != s->epoch)
        return seq_fail(s, s->values, status);
    s->runtime->active_locals = s->locals;
    s->runtime->active_locals_count = s->locals_count;
    seq_refresh_limit(s);
    return s->values;
}

/* Macro families: each expansion has a fixed input/output kind, expression,
 * and trap predicate. No descriptor type/operator selection on the hot path.
 * Kind mismatch uses the existing public handler's cross-kind contract. */
#define BINARY(code, in_kind, field, ctype, outkind, outfield, bits, sign, guard, expr) \
SEQ_DELEGATE(seq_##code) { \
    SEQ_NEED(2) \
    if (top[-2].kind != fa_job_value_##in_kind || top[-1].kind != fa_job_value_##in_kind) \
        return seq_generic(s, op, top); \
    const ctype left = top[-2].payload.field, right = top[-1].payload.field; \
    if (!(guard)) return seq_generic(s, op, top); \
    fa_JobValue result = {0}; \
    result.kind = fa_job_value_##outkind; result.bit_width = bits; result.is_signed = sign; \
    result.payload.outfield = (expr); \
    top[-2] = result; return top - 1; \
}
#define UNARY(code, in_kind, field, ctype, outkind, outfield, bits, sign, expr) \
SEQ_DELEGATE(seq_##code) { \
    SEQ_NEED(1) \
    if (top[-1].kind != fa_job_value_##in_kind) return seq_generic(s, op, top); \
    const ctype value = top[-1].payload.field; \
    fa_JobValue result = {0}; \
    result.kind = fa_job_value_##outkind; result.bit_width = bits; result.is_signed = sign; \
    result.payload.outfield = (expr); top[-1] = result; return top; \
}

#define SEQUENCE_BINARY(X) \
    X(6A, i32, u32_value, u32, i32, u32_value, 32, true, true, left + right) \
    X(6B, i32, u32_value, u32, i32, u32_value, 32, true, true, left - right) \
    X(6C, i32, u32_value, u32, i32, u32_value, 32, true, true, left * right) \
    X(6D, i32, i32_value, i32, i32, u32_value, 32, true, right != 0 && !(left == INT32_MIN && right == -1), left / right) \
    X(6E, i32, u32_value, u32, i32, u32_value, 32, false, right != 0, left / right) \
    X(6F, i32, i32_value, i32, i32, u32_value, 32, true, right != 0, (left == INT32_MIN && right == -1) ? 0 : left % right) \
    X(70, i32, u32_value, u32, i32, u32_value, 32, false, right != 0, left % right) \
    X(71, i32, u32_value, u32, i32, u32_value, 32, true, true, left & right) \
    X(72, i32, u32_value, u32, i32, u32_value, 32, true, true, left | right) \
    X(73, i32, u32_value, u32, i32, u32_value, 32, true, true, left ^ right) \
    X(74, i32, u32_value, u32, i32, u32_value, 32, true, true, left << (right & 31U)) \
    X(75, i32, i32_value, i32, i32, u32_value, 32, true, true, left >> (right & 31U)) \
    X(76, i32, u32_value, u32, i32, u32_value, 32, false, true, left >> (right & 31U)) \
    X(77, i32, u32_value, u32, i32, u32_value, 32, true, true, rotl32(left, right & 31U)) \
    X(78, i32, u32_value, u32, i32, u32_value, 32, true, true, rotr32(left, right & 31U)) \
    X(46, i32, u32_value, u32, i32, u32_value, 32, false, true, left == right) \
    X(47, i32, u32_value, u32, i32, u32_value, 32, false, true, left != right) \
    X(48, i32, i32_value, i32, i32, u32_value, 32, false, true, left < right) \
    X(49, i32, u32_value, u32, i32, u32_value, 32, false, true, left < right) \
    X(4A, i32, i32_value, i32, i32, u32_value, 32, false, true, left > right) \
    X(4B, i32, u32_value, u32, i32, u32_value, 32, false, true, left > right) \
    X(4C, i32, i32_value, i32, i32, u32_value, 32, false, true, left <= right) \
    X(4D, i32, u32_value, u32, i32, u32_value, 32, false, true, left <= right) \
    X(4E, i32, i32_value, i32, i32, u32_value, 32, false, true, left >= right) \
    X(4F, i32, u32_value, u32, i32, u32_value, 32, false, true, left >= right) \
    X(7C, i64, u64_value, u64, i64, u64_value, 64, true, true, left + right) \
    X(7D, i64, u64_value, u64, i64, u64_value, 64, true, true, left - right) \
    X(7E, i64, u64_value, u64, i64, u64_value, 64, true, true, left * right) \
    X(7F, i64, i64_value, i64, i64, u64_value, 64, true, right != 0 && !(left == INT64_MIN && right == -1), left / right) \
    X(80, i64, u64_value, u64, i64, u64_value, 64, false, right != 0, left / right) \
    X(81, i64, i64_value, i64, i64, u64_value, 64, true, right != 0, (left == INT64_MIN && right == -1) ? 0 : left % right) \
    X(82, i64, u64_value, u64, i64, u64_value, 64, false, right != 0, left % right) \
    X(83, i64, u64_value, u64, i64, u64_value, 64, true, true, left & right) \
    X(84, i64, u64_value, u64, i64, u64_value, 64, true, true, left | right) \
    X(85, i64, u64_value, u64, i64, u64_value, 64, true, true, left ^ right) \
    X(86, i64, u64_value, u64, i64, u64_value, 64, true, true, left << (right & 63U)) \
    X(87, i64, i64_value, i64, i64, u64_value, 64, true, true, left >> (right & 63U)) \
    X(88, i64, u64_value, u64, i64, u64_value, 64, false, true, left >> (right & 63U)) \
    X(89, i64, u64_value, u64, i64, u64_value, 64, true, true, rotl64(left, right & 63U)) \
    X(8A, i64, u64_value, u64, i64, u64_value, 64, true, true, rotr64(left, right & 63U)) \
    X(51, i64, u64_value, u64, i32, u32_value, 32, false, true, left == right) \
    X(52, i64, u64_value, u64, i32, u32_value, 32, false, true, left != right) \
    X(53, i64, i64_value, i64, i32, u32_value, 32, false, true, left < right) \
    X(54, i64, u64_value, u64, i32, u32_value, 32, false, true, left < right) \
    X(55, i64, i64_value, i64, i32, u32_value, 32, false, true, left > right) \
    X(56, i64, u64_value, u64, i32, u32_value, 32, false, true, left > right) \
    X(57, i64, i64_value, i64, i32, u32_value, 32, false, true, left <= right) \
    X(58, i64, u64_value, u64, i32, u32_value, 32, false, true, left <= right) \
    X(59, i64, i64_value, i64, i32, u32_value, 32, false, true, left >= right) \
    X(5A, i64, u64_value, u64, i32, u32_value, 32, false, true, left >= right) \
    X(92, f32, f32_value, f64, f32, f32_value, 32, false, true, left + right) \
    X(93, f32, f32_value, f64, f32, f32_value, 32, false, true, left - right) \
    X(94, f32, f32_value, f64, f32, f32_value, 32, false, true, left * right) \
    X(95, f32, f32_value, f64, f32, f32_value, 32, false, true, left / right) \
    X(96, f32, f32_value, f32, f32, f32_value, 32, false, true, fminf(left, right)) \
    X(97, f32, f32_value, f32, f32, f32_value, 32, false, true, fmaxf(left, right)) \
    X(98, f32, f32_value, f32, f32, f32_value, 32, false, true, copysignf(left, right)) \
    X(5B, f32, f32_value, f32, i32, u32_value, 32, false, true, left == right) \
    X(5C, f32, f32_value, f32, i32, u32_value, 32, false, true, left != right) \
    X(5D, f32, f32_value, f32, i32, u32_value, 32, false, true, left < right) \
    X(5E, f32, f32_value, f32, i32, u32_value, 32, false, true, left > right) \
    X(5F, f32, f32_value, f32, i32, u32_value, 32, false, true, left <= right) \
    X(60, f32, f32_value, f32, i32, u32_value, 32, false, true, left >= right) \
    X(A0, f64, f64_value, f64, f64, f64_value, 64, false, true, left + right) \
    X(A1, f64, f64_value, f64, f64, f64_value, 64, false, true, left - right) \
    X(A2, f64, f64_value, f64, f64, f64_value, 64, false, true, left * right) \
    X(A3, f64, f64_value, f64, f64, f64_value, 64, false, true, left / right) \
    X(A4, f64, f64_value, f64, f64, f64_value, 64, false, true, fmin(left, right)) \
    X(A5, f64, f64_value, f64, f64, f64_value, 64, false, true, fmax(left, right)) \
    X(A6, f64, f64_value, f64, f64, f64_value, 64, false, true, copysign(left, right)) \
    X(61, f64, f64_value, f64, i32, u32_value, 32, false, true, left == right) \
    X(62, f64, f64_value, f64, i32, u32_value, 32, false, true, left != right) \
    X(63, f64, f64_value, f64, i32, u32_value, 32, false, true, left < right) \
    X(64, f64, f64_value, f64, i32, u32_value, 32, false, true, left > right) \
    X(65, f64, f64_value, f64, i32, u32_value, 32, false, true, left <= right) \
    X(66, f64, f64_value, f64, i32, u32_value, 32, false, true, left >= right)
SEQUENCE_BINARY(BINARY)

#define SEQUENCE_UNARY(X) \
    X(67, i32, u32_value, u32, i32, u32_value, 32, false, clz32(value)) \
    X(68, i32, u32_value, u32, i32, u32_value, 32, false, ctz32(value)) \
    X(69, i32, u32_value, u32, i32, u32_value, 32, false, popcnt32(value)) \
    X(45, i32, u32_value, u32, i32, u32_value, 32, false, value == 0) \
    X(79, i64, u64_value, u64, i64, u64_value, 64, false, clz64(value)) \
    X(7A, i64, u64_value, u64, i64, u64_value, 64, false, ctz64(value)) \
    X(7B, i64, u64_value, u64, i64, u64_value, 64, false, popcnt64(value)) \
    X(50, i64, u64_value, u64, i32, u32_value, 32, false, value == 0) \
    X(8B, f32, f32_value, f32, f32, f32_value, 32, false, fabsf(value)) \
    X(8C, f32, f32_value, f32, f32, f32_value, 32, false, -value) \
    X(8D, f32, f32_value, f32, f32, f32_value, 32, false, ceilf(value)) \
    X(8E, f32, f32_value, f32, f32, f32_value, 32, false, floorf(value)) \
    X(8F, f32, f32_value, f32, f32, f32_value, 32, false, truncf(value)) \
    X(90, f32, f32_value, f32, f32, f32_value, 32, false, nearbyintf(value)) \
    X(91, f32, f32_value, f32, f32, f32_value, 32, false, sqrtf(value)) \
    X(99, f64, f64_value, f64, f64, f64_value, 64, false, fabs(value)) \
    X(9A, f64, f64_value, f64, f64, f64_value, 64, false, -value) \
    X(9B, f64, f64_value, f64, f64, f64_value, 64, false, ceil(value)) \
    X(9C, f64, f64_value, f64, f64, f64_value, 64, false, floor(value)) \
    X(9D, f64, f64_value, f64, f64, f64_value, 64, false, trunc(value)) \
    X(9E, f64, f64_value, f64, f64, f64_value, 64, false, nearbyint(value)) \
    X(9F, f64, f64_value, f64, f64, f64_value, 64, false, sqrt(value)) \
    X(A7, i64, u64_value, u64, i32, u32_value, 32, true, (u32)value) \
    X(AC, i32, u32_value, u32, i64, u64_value, 64, true, (u64)(i64)(i32)value) \
    X(AD, i32, u32_value, u32, i64, u64_value, 64, false, value) \
    X(B2, i32, u32_value, u32, f32, f32_value, 32, false, (f32)(i32)value) \
    X(B3, i32, u32_value, u32, f32, f32_value, 32, false, (f32)value) \
    X(B4, i64, u64_value, u64, f32, f32_value, 32, false, (f32)(i64)value) \
    X(B5, i64, u64_value, u64, f32, f32_value, 32, false, (f32)value) \
    X(B7, i32, u32_value, u32, f64, f64_value, 64, false, (f64)(i32)value) \
    X(B8, i32, u32_value, u32, f64, f64_value, 64, false, (f64)value) \
    X(B9, i64, u64_value, u64, f64, f64_value, 64, false, (f64)(i64)value) \
    X(BA, i64, u64_value, u64, f64, f64_value, 64, false, (f64)value) \
    X(B6, f64, f64_value, f64, f32, f32_value, 32, false, (f32)value) \
    X(BB, f32, f32_value, f32, f64, f64_value, 64, false, value) \
    X(C0, i32, u32_value, u32, i32, u32_value, 32, true, (u32)(i32)(int8_t)value) \
    X(C1, i32, u32_value, u32, i32, u32_value, 32, true, (u32)(i32)(int16_t)value) \
    X(C2, i64, u64_value, u64, i64, u64_value, 64, true, (u64)(i64)(int8_t)value) \
    X(C3, i64, u64_value, u64, i64, u64_value, 64, true, (u64)(i64)(int16_t)value) \
    X(C4, i64, u64_value, u64, i64, u64_value, 64, true, (u64)(i64)(int32_t)value)
SEQUENCE_UNARY(UNARY)


/* Truncation predicates are checked before touching the source register. */
#define TRUNC(code, in_kind, field, outkind, outfield, bits, sign) \
SEQ_DELEGATE(seq_##code) { \
    SEQ_NEED(1) \
    u64 raw = 0; \
    if (top[-1].kind != fa_job_value_##in_kind || \
        !trunc_f64_to_i##bits(top[-1].payload.field, sign, &raw)) return seq_generic(s, op, top); \
    fa_JobValue v = {0}; v.kind = fa_job_value_##outkind; v.bit_width = bits; v.is_signed = sign; \
    v.payload.outfield = raw; top[-1] = v; return top; \
}
#define SEQUENCE_TRUNC(X) \
    X(A8, f32, f32_value, i32, u32_value, 32, true) \
    X(A9, f32, f32_value, i32, u32_value, 32, false) \
    X(AA, f64, f64_value, i32, u32_value, 32, true) \
    X(AB, f64, f64_value, i32, u32_value, 32, false) \
    X(AE, f32, f32_value, i64, u64_value, 64, true) \
    X(AF, f32, f32_value, i64, u64_value, 64, false) \
    X(B0, f64, f64_value, i64, u64_value, 64, true) \
    X(B1, f64, f64_value, i64, u64_value, 64, false)
SEQUENCE_TRUNC(TRUNC)

#define REINTERPRET(code, in_kind, field, outkind, outfield, bits, sign) \
SEQ_DELEGATE(seq_##code) { \
    SEQ_NEED(1) \
    if (top[-1].kind != fa_job_value_##in_kind) return seq_generic(s, op, top); \
    fa_JobValue v = {0}; v.kind = fa_job_value_##outkind; v.bit_width = bits; v.is_signed = sign; \
    memcpy(&v.payload.outfield, &top[-1].payload.field, bits/8); \
    top[-1] = v; return top; \
}
#define SEQUENCE_REINTERPRET(X) \
    X(BC, f32, f32_value, i32, u32_value, 32, true) \
    X(BD, f64, f64_value, i64, u64_value, 64, true) \
    X(BE, i32, u32_value, f32, f32_value, 32, false) \
    X(BF, i64, u64_value, f64, f64_value, 64, false)
SEQUENCE_REINTERPRET(REINTERPRET)

#define CONSTANT(code, in_kind, field, bits, sign) \
SEQ_DELEGATE(seq_##code) { \
    fa_JobValue v = {0}; v.kind = fa_job_value_##in_kind; v.bit_width = bits; v.is_signed = sign; \
    memcpy(&v.payload.field, op->immediate, bits/8); return seq_push(s, top, &v); \
}
#define SEQUENCE_CONSTANT(X) \
    X(41, i32, i32_value, 32, true) \
    X(42, i64, i64_value, 64, true) \
    X(43, f32, f32_value, 32, false) \
    X(44, f64, f64_value, 64, false)
SEQUENCE_CONSTANT(CONSTANT)

static uint32_t seq_index(const fa_JitPreparedOp* op) {
    uint32_t index; memcpy(&index, op->immediate, sizeof(index)); return index;
}
SEQ_DELEGATE(seq_20) {
    const uint32_t i = seq_index(op);
    if (i >= s->locals_count) return seq_generic(s, op, top);
    return seq_push(s, top, &s->locals[i]);
}
SEQ_DELEGATE(seq_21) {
    const uint32_t i = seq_index(op);
    if (i >= s->locals_count) return seq_generic(s, op, top);
    SEQ_NEED(1)
    s->locals[i] = top[-1]; return top - 1;
}
SEQ_DELEGATE(seq_22) {
    const uint32_t i = seq_index(op);
    if (i >= s->locals_count) return seq_generic(s, op, top);
    SEQ_NEED(1)
    s->locals[i] = top[-1]; return top;
}
SEQ_DELEGATE(seq_1A) {
    SEQ_NEED(1)
    return top - 1;
}
SEQ_DELEGATE(seq_1B) {
    SEQ_NEED(3)
    if (!job_value_truthy(&top[-1])) top[-3] = top[-2];
    return top - 2;
}

static inline bool seq_matches(const fa_JobValue* value, uint32_t valtype) {
    return valtype <= UINT8_MAX && job_value_matches_valtype(value, (uint8_t)valtype);
}
/* Globals: resolve live storage on every access; a missing module, bad index,
 * type mismatch, or immutable target takes the checked handler. */
static const WasmGlobal* seq_global(const Seq* s, uint32_t i) {
    const fa_Runtime* r = s->runtime;
    if (!r->module || !r->module->globals || !r->globals ||
        i >= r->globals_count || i >= r->module->num_globals) return NULL;
    return &r->module->globals[i];
}
SEQ_DELEGATE(seq_23) {
    const uint32_t i = seq_index(op);
    const WasmGlobal* global = seq_global(s, i);
    if (!global || !seq_matches(&s->runtime->globals[i], global->valtype)) return seq_generic(s, op, top);
    return seq_push(s, top, &s->runtime->globals[i]);
}
SEQ_DELEGATE(seq_24) {
    const uint32_t i = seq_index(op);
    const WasmGlobal* global = seq_global(s, i);
    SEQ_NEED(1)
    if (!global || !global->is_mutable || !seq_matches(&top[-1], global->valtype))
        return seq_generic(s, op, top);
    s->runtime->globals[i] = top[-1]; return top - 1;
}

/* Control family. The runtime decoder remains the reference implementation:
 * whenever a check fails (no frame, trap, uncommon arity) the delegate bails
 * before changing logical state and the common path repeats the instruction. */
SEQ_DELEGATE(seq_bail) {
    (void)op;
    return seq_event(s, top, SEQ_BAIL);
}

/* Keep the newest n values and discard operands above height. Returns the new
 * top, or NULL with s->top holding an unchanged logical stack. */
static fa_JobValue* seq_unwind(Seq* s, fa_JobValue* top, size_t height,
                               const uint32_t* types, uint32_t n) {
    s->top = top;
    if (n >= SEQUENCE_REGISTERS) return NULL;
    if (top < s->values + n) {
        if (!seq_refill(s, top, n)) return NULL;
        s->top = top = s->values + n;
    }
    fa_JobStack* stack = &s->job->stack;
    if (stack->size + (size_t)(top - s->values) < height + n) return NULL;
    const fa_JobValue* results = top - n;
    for (uint32_t i = 0; i < n; ++i) {
        if (!seq_matches(&results[i], types[i])) return NULL;
    }
    size_t keep = 0;
    if (height >= stack->size) {
        keep = height - stack->size;
    } else {
        while (stack->size > height) fa_JobStack_pop(stack, NULL);
        seq_refresh_limit(s);
    }
    if (n && results != s->values + keep) memmove(s->values + keep, results, n * sizeof(*results));
    return s->values + keep + n;
}

/* Take label if possible. On failure s->top holds the unchanged operands. */
static bool seq_take_branch(Seq* s, fa_JobValue* top, uint32_t label) {
    fa_RuntimeCallFrame* frame = s->frame;
    s->top = top;
    if (!frame || label >= frame->control_depth) return false;
    const uint32_t index = frame->control_depth - 1U - label;
    const fa_RuntimeControlFrame* target = &frame->control_stack[index];
    const uint32_t* types = NULL;
    uint32_t count = 0;
    fa_frame_label_types(target, &types, &count);
    top = seq_unwind(s, top, target->stack_height, types, count);
    if (!top) return false;
    s->event = SEQ_JUMP;
    if (target->type == FA_CONTROL_LOOP) {
        s->jump_pc = target->start_pc;
        frame->control_depth = index + 1U;
        s->run->loop_hits++;
    } else {
        s->jump_pc = target->end_pc;
        frame->control_depth = index;
        if (index == 0) {
            s->event = SEQ_EXIT;
            s->run->exit = FA_SEQUENCE_RETURN;
        }
    }
    s->top = top;
    return true;
}

static fa_JobValue* seq_branch(Seq* s, fa_JobValue* top, uint32_t label) {
    return seq_take_branch(s, top, label) ? NULL : seq_event(s, s->top, SEQ_BAIL);
}
/* top[-1] is a consumed condition/index: restore it if the branch must bail. */
static fa_JobValue* seq_branch_consuming(Seq* s, fa_JobValue* top, uint32_t label) {
    const fa_JobValue consumed = top[-1];
    if (seq_take_branch(s, top - 1, label)) return NULL;
    *s->top = consumed;
    return seq_event(s, s->top + 1, SEQ_BAIL);
}

static bool seq_enter(Seq* s, const fa_JitPreparedOp* op, const fa_SequenceBlock* bound,
                      fa_RuntimeControlType type, const fa_JobValue* top) {
    fa_RuntimeCallFrame* frame = s->frame;
    if (!frame || frame->control_depth >= frame->control_capacity) return false;
    fa_RuntimeBlock block;
    block.param_types = NULL;
    block.param_count = 0;
    block.result_types = bound->result_types;
    block.result_count = bound->result_count;
    block.opcode_pc = op->source_pc;
    block.body_pc = op->next_pc;
    block.else_pc = bound->else_pc;
    block.end_pc = bound->end_pc;
    fa_frame_control_push(frame, &block, type, s->job->stack.size + (size_t)(top - s->values));
    return true;
}
SEQ_DELEGATE(seq_01) { (void)s; (void)op; return top; }
SEQ_DELEGATE(seq_02) {
    fa_SequenceBlock block;
    memcpy(&block, op->immediate, sizeof(block));
    return seq_enter(s, op, &block, FA_CONTROL_BLOCK, top) ? top : seq_bail(s, op, top);
}
SEQ_DELEGATE(seq_03) {
    fa_SequenceBlock block;
    memcpy(&block, op->immediate, sizeof(block));
    return seq_enter(s, op, &block, FA_CONTROL_LOOP, top) ? top : seq_bail(s, op, top);
}
SEQ_DELEGATE(seq_04) {
    if (!s->frame) return seq_bail(s, op, top);
    if (top == s->values) {
        if (!seq_refill(s, top, 1)) return seq_bail(s, op, top);
        top = s->values + 1;
    }
    fa_SequenceBlock block;
    memcpy(&block, op->immediate, sizeof(block));
    const bool taken = job_value_truthy(&top[-1]);
    if (taken || block.else_pc) {
        if (!seq_enter(s, op, &block, FA_CONTROL_IF, top - 1)) return seq_bail(s, op, top);
        if (taken) return top - 1;
        s->jump_pc = block.else_pc;
    } else {
        s->jump_pc = block.end_pc;
    }
    return seq_event(s, top - 1, SEQ_JUMP);
}
SEQ_DELEGATE(seq_05) { (void)op; return seq_branch(s, top, 0); }
SEQ_DELEGATE(seq_0B) {
    fa_RuntimeCallFrame* frame = s->frame;
    if (!frame || frame->control_depth == 0) return seq_bail(s, op, top);
    if (frame->control_depth == 1) return seq_branch(s, top, 0);
    const fa_RuntimeControlFrame* block = &frame->control_stack[frame->control_depth - 1U];
    top = seq_unwind(s, top, block->stack_height, block->result_types, block->result_count);
    if (!top) return seq_event(s, s->top, SEQ_BAIL);
    frame->control_depth--;
    return top;
}
SEQ_DELEGATE(seq_0C) { return seq_branch(s, top, seq_index(op)); }
SEQ_DELEGATE(seq_0D) {
    if (top == s->values) {
        if (!seq_refill(s, top, 1)) return seq_bail(s, op, top);
        top = s->values + 1;
    }
    if (top[-1].kind == fa_job_value_i32 ? !top[-1].payload.u32_value : !job_value_truthy(&top[-1]))
        return top - 1;
    return seq_branch_consuming(s, top, seq_index(op));
}
SEQ_DELEGATE(seq_0E) {
    if (!s->frame) return seq_bail(s, op, top);
    if (top == s->values) {
        if (!seq_refill(s, top, 1)) return seq_bail(s, op, top);
        top = s->values + 1;
    }
    if (top[-1].kind != fa_job_value_i32) return seq_bail(s, op, top);
    fa_SequenceBranchTable table;
    memcpy(&table, op->immediate, sizeof(table));
    uint32_t skip = top[-1].payload.u32_value;
    if (skip > table.count) skip = table.count;
    /* The decoder validated every label before binding this record. */
    const uint8_t* cursor = s->frame->body + table.labels_pc;
    while (skip) {
        if (!(*cursor++ & 0x80U)) skip--;
    }
    uint32_t label = 0, shift = 0;
    do {
        if (shift < 32U) label |= (uint32_t)(*cursor & 0x7FU) << shift;
        shift += 7U;
    } while (*cursor++ & 0x80U);
    return seq_branch_consuming(s, top, label);
}
SEQ_DELEGATE(seq_0F) {
    if (!s->frame || s->frame->control_depth == 0) return seq_bail(s, op, top);
    return seq_branch(s, top, s->frame->control_depth - 1U);
}
/* Calls stop the run with public arguments; the runtime owns call frames. */
SEQ_DELEGATE(seq_10) {
    if (!s->frame) return seq_bail(s, op, top);
    s->run->call_target = seq_index(op);
    s->run->exit = FA_SEQUENCE_CALL;
    return seq_event(s, top, SEQ_EXIT);
}
SEQ_DELEGATE(seq_11) {
    if (!s->frame) return seq_bail(s, op, top);
    int status = seq_run_handler(s, op, top);
    if (status == FA_RUNTIME_OK && s->job->instructionPointer > UINT32_MAX) status = FA_RUNTIME_ERR_TRAP;
    if (status != FA_RUNTIME_OK) return seq_fail(s, s->values, status);
    s->run->call_target = (uint32_t)s->job->instructionPointer;
    s->run->exit = FA_SEQUENCE_CALL;
    s->job->instructionPointer = 0;
    return seq_event(s, s->values, SEQ_EXIT);
}

/* Memory family: bind static memarg once; resolve the live memory on every
 * invocation. Never cache host buffers, and enter the checked generic boundary
 * for unloaded memory, invalid types, overflow or OOB before changing state. */
void fa_ops_sequence_bind(fa_JitPreparedOp* op) {
    const uint8_t code = op->descriptor->id;
    op->scalar_hits = op->immediate_size != 0;
    if (code < 0x28 || code > 0x3E || op->arg_count < 2) return;
    op->memory_index = 0;
    size_t offset = 0;
    if (op->arg_count == 3) {
        memcpy(&op->memory_index, op->immediate, sizeof(uint32_t));
        offset += op->arg_sizes[0];
    }
    offset += op->arg_sizes[op->arg_count - 2];
    op->memory_offset = 0;
    memcpy(&op->memory_offset, op->immediate + offset, op->arg_sizes[op->arg_count - 1]);
}

static uint8_t* seq_address(Seq* s, const fa_JitPreparedOp* op, const fa_JobValue* value, size_t width) {
    if (op->memory_index >= s->runtime->memories_count) return NULL;
    fa_RuntimeMemory* m = &s->runtime->memories[op->memory_index];
    if (!m->data || m->is_spilled || value->kind != (m->is_memory64 ? fa_job_value_i64 : fa_job_value_i32)) return NULL;
    const u64 base = m->is_memory64 ? value->payload.u64_value : value->payload.u32_value;
    if (op->memory_offset > UINT64_MAX - base) return NULL;
    const u64 addr = base + op->memory_offset;
    if (addr > SIZE_MAX || addr > m->size_bytes || width > m->size_bytes - addr) return NULL;
    return m->data + (size_t)addr;
}
#define LOAD(code, outkind, field, ctype, bits, sign) \
SEQ_DELEGATE(seq_##code) { \
    SEQ_NEED(1) \
    uint8_t* addr = seq_address(s, op, &top[-1], sizeof(ctype)); \
    if (!addr) return seq_generic(s, op, top); \
    ctype raw; memcpy(&raw, addr, sizeof(raw)); \
    fa_JobValue v = {0}; v.kind = fa_job_value_##outkind; v.bit_width = bits; v.is_signed = sign; \
    v.payload.field = raw; top[-1] = v; return top; \
}
#define STORE(code, in_kind, field, ctype) \
SEQ_DELEGATE(seq_##code) { \
    SEQ_NEED(2) \
    if (top[-1].kind != fa_job_value_##in_kind) return seq_generic(s, op, top); \
    uint8_t* addr = seq_address(s, op, &top[-2], sizeof(ctype)); \
    if (!addr) return seq_generic(s, op, top); \
    const ctype raw = (ctype)top[-1].payload.field; memcpy(addr, &raw, sizeof(raw)); \
    return top - 2; \
}
#define SEQUENCE_LOAD(X) \
    X(28, i32, i32_value, i32, 32, true) \
    X(29, i64, i64_value, i64, 64, true) \
    X(2A, f32, f32_value, f32, 32, false) \
    X(2B, f64, f64_value, f64, 64, false) \
    X(2C, i32, i32_value, i8, 32, true) \
    X(2D, i32, u32_value, u8, 32, false) \
    X(2E, i32, i32_value, i16, 32, true) \
    X(2F, i32, u32_value, u16, 32, false) \
    X(30, i64, i64_value, i8, 64, true) \
    X(31, i64, u64_value, u8, 64, false) \
    X(32, i64, i64_value, i16, 64, true) \
    X(33, i64, u64_value, u16, 64, false) \
    X(34, i64, i64_value, i32, 64, true) \
    X(35, i64, u64_value, u32, 64, false)
SEQUENCE_LOAD(LOAD)

#define SEQUENCE_STORE(X) \
    X(36, i32, u32_value, u32) \
    X(37, i64, u64_value, u64) \
    X(38, f32, f32_value, f32) \
    X(39, f64, f64_value, f64) \
    X(3A, i32, u32_value, u8) \
    X(3B, i32, u32_value, u16) \
    X(3C, i64, u64_value, u8) \
    X(3D, i64, u64_value, u16) \
    X(3E, i64, u64_value, u32)
SEQUENCE_STORE(STORE)

#if FA_SEQUENCE_FUSION
/* Operand fusion: a record headed by local.get or a constant absorbs the binary
 * operator (or load) that consumes it, plus a local.set/tee of the result. The
 * head keeps its own operand bytes; a second operand sits at +8. Names give the
 * operand sources: S register, L local, C constant.
 *
 * All local indices were range-checked when fusing. Every remaining condition is
 * checked before any state changes; otherwise the record splits and its
 * instructions run one by one, reproducing traps, cross-kind behavior and
 * depth-cap timing exactly. */
#define FUSED_SECOND 8U

static uint32_t seq_second_index(const fa_JitPreparedOp* op) {
    uint32_t index; memcpy(&index, op->immediate + FUSED_SECOND, sizeof(index)); return index;
}
static inline fa_JobValue* seq_store_result(Seq* s, const fa_JitPreparedOp* op,
                                            fa_JobValue* slot, const fa_JobValue* result) {
    if (op->fused_store) {
        s->locals[op->memory_index] = *result;
        if (op->fused_store == 0x21) return slot;
    }
    *slot = *result;
    return slot + 1;
}

#define FUSED(name, code, in_kind, field, ctype, outkind, outfield, bits, sign, guard, expr, ready, load_left, load_right, slot) \
SEQ_DELEGATE(name##code) { \
    if (!(ready)) return seq_event(s, top, SEQ_SPLIT); \
    fa_JobValuePayload l, r; \
    load_left(in_kind, field) \
    load_right(in_kind, field) \
    const ctype left = l.field, right = r.field; \
    if (!(guard)) return seq_event(s, top, SEQ_SPLIT); \
    fa_JobValue result = {0}; \
    result.kind = fa_job_value_##outkind; result.bit_width = bits; result.is_signed = sign; \
    result.payload.outfield = (expr); \
    return seq_store_result(s, op, slot, &result); \
}
#define FROM_VALUE(target, source, in_kind, field) { \
    const fa_JobValue* v = (source); \
    if (v->kind != fa_job_value_##in_kind) return seq_event(s, top, SEQ_SPLIT); \
    target.field = v->payload.field; }
#define LEFT_REGISTER(in_kind, field) FROM_VALUE(l, &top[-1], in_kind, field)
#define LEFT_LOCAL(in_kind, field) FROM_VALUE(l, &s->locals[seq_index(op)], in_kind, field)
#define RIGHT_LOCAL(in_kind, field) FROM_VALUE(r, &s->locals[seq_index(op)], in_kind, field)
#define RIGHT_LOCAL2(in_kind, field) FROM_VALUE(r, &s->locals[seq_second_index(op)], in_kind, field)
#define RIGHT_CONST(in_kind, field) memcpy(&r.field, op->immediate, sizeof(r.field));
#define RIGHT_CONST2(in_kind, field) memcpy(&r.field, op->immediate + FUSED_SECOND, sizeof(r.field));

/* limit covers the deepest intermediate push of the unfused instructions. */
#define FUSED_SL(code, k, f, c, ok, of, b, sg, g, e) \
    FUSED(seq_sl_, code, k, f, c, ok, of, b, sg, g, e, top > s->values && top < s->limit, LEFT_REGISTER, RIGHT_LOCAL, top - 1)
#define FUSED_SC(code, k, f, c, ok, of, b, sg, g, e) \
    FUSED(seq_sc_, code, k, f, c, ok, of, b, sg, g, e, top > s->values && top < s->limit, LEFT_REGISTER, RIGHT_CONST, top - 1)
#define FUSED_LL(code, k, f, c, ok, of, b, sg, g, e) \
    FUSED(seq_ll_, code, k, f, c, ok, of, b, sg, g, e, top + 1 < s->limit, LEFT_LOCAL, RIGHT_LOCAL2, top)
#define FUSED_LC(code, k, f, c, ok, of, b, sg, g, e) \
    FUSED(seq_lc_, code, k, f, c, ok, of, b, sg, g, e, top + 1 < s->limit, LEFT_LOCAL, RIGHT_CONST2, top)
SEQUENCE_BINARY(FUSED_SL)
SEQUENCE_BINARY(FUSED_SC)
SEQUENCE_BINARY(FUSED_LL)
SEQUENCE_BINARY(FUSED_LC)

/* The load's static memarg is copied to the head, so it cannot also fold a
 * store: memory_index holds the memory here. */
#define FUSED_LOAD(code, outkind, field, ctype, bits, sign) \
SEQ_DELEGATE(seq_load_##code) { \
    uint8_t* addr = top < s->limit ? seq_address(s, op, &s->locals[seq_index(op)], sizeof(ctype)) : NULL; \
    if (!addr) return seq_event(s, top, SEQ_SPLIT); \
    ctype raw; memcpy(&raw, addr, sizeof(raw)); \
    fa_JobValue v = {0}; v.kind = fa_job_value_##outkind; v.bit_width = bits; v.is_signed = sign; \
    v.payload.field = raw; *top = v; return top + 1; \
}
SEQUENCE_LOAD(FUSED_LOAD)

typedef struct {
    fa_SequenceOperation register_local, register_const, local_local, local_const;
    fa_JobValueKind kind;
} FusedBinary;
static const FusedBinary kFusedBinary[0xA7 - 0x46] = {
#define MAP(code, in_kind, ...) [0x##code - 0x46] = { \
    seq_sl_##code, seq_sc_##code, seq_ll_##code, seq_lc_##code, fa_job_value_##in_kind },
    SEQUENCE_BINARY(MAP)
#undef MAP
};
static const fa_SequenceOperation kFusedLoad[0x36 - 0x28] = {
#define MAP(code, ...) [0x##code - 0x28] = seq_load_##code,
    SEQUENCE_LOAD(MAP)
#undef MAP
};

static const FusedBinary* seq_fused_binary(const fa_JitPreparedOp* op) {
    if (!op || op->descriptor->id < 0x46 || op->descriptor->id > 0xA6) return NULL;
    const FusedBinary* fused = &kFusedBinary[op->descriptor->id - 0x46];
    return fused->register_local ? fused : NULL;
}
static bool seq_is_const(const fa_JitPreparedOp* op, fa_JobValueKind kind) {
    const uint8_t id = op->descriptor->id;
    return id >= 0x41 && id <= 0x44 && kind == (fa_JobValueKind)(fa_job_value_i32 + (id - 0x41));
}
#endif

fa_SequenceOperation fa_ops_sequence_operation(uint8_t opcode) {
    static const fa_SequenceOperation table[256] = {
#define MAP(code, ...) [0x##code] = seq_##code,
        SEQUENCE_BINARY(MAP)
        SEQUENCE_UNARY(MAP)
        SEQUENCE_TRUNC(MAP)
        SEQUENCE_REINTERPRET(MAP)
        SEQUENCE_CONSTANT(MAP)
        SEQUENCE_LOAD(MAP)
        SEQUENCE_STORE(MAP)
#undef MAP
        [0x00] = seq_bail, [0x01] = seq_01, [0x02] = seq_02, [0x03] = seq_03,
        [0x04] = seq_04, [0x05] = seq_05, [0x0B] = seq_0B, [0x0C] = seq_0C,
        [0x0D] = seq_0D, [0x0E] = seq_0E, [0x0F] = seq_0F,
        [0x10] = seq_10, [0x11] = seq_11,
        [0x20] = seq_20, [0x21] = seq_21, [0x22] = seq_22,
        [0x23] = seq_23, [0x24] = seq_24,
        [0x1A] = seq_1A, [0x1B] = seq_1B
    };
    return table[opcode] ? table[opcode] : seq_generic;
}

/* A successor is runnable once the common decoder has bound it at this pc. */
static fa_JitPreparedOp* seq_resolve(const fa_SequenceRun* run, uint32_t pc) {
    if (pc >= run->map_size) return NULL;
    const int32_t index = run->pc_to_index[pc];
    if (index < 0 || (size_t)index >= run->program->count) return NULL;
    fa_JitPreparedOp* op = &run->program->ops[index];
    if (op->source_pc != pc || op->next_pc <= pc || op->next_pc > run->map_size ||
        !op->sequence_operation) return NULL;
    return op;
}

/* First fallthrough out of op: fuse it with its consumers when their records
 * are already bound, then cache the successor. Consumers keep their own records
 * because a branch may still enter there. */
static fa_JitPreparedOp* seq_link(const fa_SequenceRun* run, fa_JitPreparedOp* op) {
#if FA_SEQUENCE_FUSION
    const uint8_t head = op->descriptor->id;
    fa_JitPreparedOp* second = op->span == 1 && (head == 0x20 || (head >= 0x41 && head <= 0x44))
        ? seq_resolve(run, op->next_pc) : NULL;
    if (second) {
        const uint32_t locals = run->runtime->active_locals_count;
        const bool local_head = head == 0x20 && seq_index(op) < locals;
        const FusedBinary* fused = seq_fused_binary(second);
        fa_JitPreparedOp* last = second;
        fa_SequenceOperation operation = NULL;
        if (fused) {
            operation = local_head ? fused->register_local :
                        seq_is_const(op, fused->kind) ? fused->register_const : NULL;
        } else if (local_head && second->descriptor->id >= 0x28 && second->descriptor->id <= 0x35) {
            operation = kFusedLoad[second->descriptor->id - 0x28];
            op->memory_index = second->memory_index;
            op->memory_offset = second->memory_offset;
        } else if (local_head && second->immediate_size && (last = seq_resolve(run, second->next_pc)) != NULL &&
                   (fused = seq_fused_binary(last)) != NULL) {
            if (second->descriptor->id == 0x20 && seq_index(second) < locals) operation = fused->local_local;
            else if (seq_is_const(second, fused->kind)) operation = fused->local_const;
            if (operation) memcpy(op->immediate + FUSED_SECOND, second->immediate, 8U);
        }
        if (operation) {
            op->span = last == second ? 2U : 3U;
            op->scalar_hits = last == second ? 1U : 2U;
            op->exit_pc = last->next_pc;
            const fa_JitPreparedOp* store = fused ? seq_resolve(run, last->next_pc) : NULL;
            if (store && (store->descriptor->id == 0x21 || store->descriptor->id == 0x22) &&
                seq_index(store) < locals) {
                op->fused_store = store->descriptor->id;
                op->memory_index = seq_index(store);
                op->span++;
                op->scalar_hits++;
                op->exit_pc = store->next_pc;
            }
            op->sequence_operation = operation;
        } else if (last) {
            op->link = second; /* settled: these instructions never fuse */
        }
        /* op itself already ran alone this time; its next visit is fused. */
        return second;
    }
#endif
    return op->link = seq_resolve(run, op->exit_pc ? op->exit_pc : op->next_pc);
}

int fa_sequence_run(fa_SequenceRun* run) {
    if (!run || !run->program || !run->pc_to_index || !run->runtime || !run->job)
        return FA_RUNTIME_ERR_INVALID_ARGUMENT;
    run->executed = 0; run->scalar_immediates = 0; run->loop_hits = 0;
    run->exit = FA_SEQUENCE_DISPATCH; run->call_target = 0;
    fa_JitPreparedOp* op = run->job->reg_count ? NULL : seq_resolve(run, run->pc);
    if (!op) return FA_RUNTIME_OK;

    Seq s;
    s.runtime = run->runtime; s.job = run->job; s.frame = run->frame; s.run = run;
    s.locals = run->runtime->active_locals; s.locals_count = run->runtime->active_locals_count;
    s.epoch = run->program_epoch ? *run->program_epoch : 0;
    s.status = FA_RUNTIME_OK;
    seq_refresh_limit(&s);
    run->exit = FA_SEQUENCE_CONTINUE;

    fa_JobValue* top = s.values;
    size_t executed = 0, scalars = 0;
    const size_t limit = run->limit;
    uint32_t pc = run->pc;
    while (executed < limit) {
        /* Read the record before the delegate: a stopping callback may have
         * released the program, so op is off limits after an SEQ_EXIT. */
        const uint32_t span = op->span, hits = op->scalar_hits;
        const uint32_t next_pc = op->exit_pc ? op->exit_pc : op->next_pc;
        fa_JobValue* next_top = op->sequence_operation(&s, op, top);
        if (next_top) {
            top = next_top;
            executed += span; scalars += hits;
            pc = next_pc;
            fa_JitPreparedOp* next = op->link;
            if (!next && !(next = seq_link(run, op))) { run->exit = FA_SEQUENCE_DISPATCH; break; }
            op = next;
            continue;
        }
        top = s.top;
#if FA_SEQUENCE_FUSION
        if (s.event == SEQ_SPLIT) {
            const uint32_t head_pc = op->next_pc;
            next_top = fa_ops_sequence_operation(op->descriptor->id)(&s, op, top);
            executed++; scalars++;
            pc = head_pc;
            if (!next_top) { top = s.top; break; } /* locals/constants only fail */
            top = next_top;
            op = seq_resolve(run, pc);
            if (!op) { run->exit = FA_SEQUENCE_DISPATCH; break; }
            continue;
        }
#endif
        if (s.event == SEQ_BAIL) { run->exit = FA_SEQUENCE_DISPATCH; break; }
        executed += span; scalars += hits;
        if (s.event == SEQ_EXIT) { pc = next_pc; break; }
        /* Taken branch: structured control makes targets static except for
         * br_table, so the link is checked rather than trusted. */
        pc = s.jump_pc;
        fa_JitPreparedOp* next = op->branch_link;
        if (!next || next->source_pc != pc) {
            next = seq_resolve(run, pc);
            if (!next) { run->exit = FA_SEQUENCE_DISPATCH; break; }
            op->branch_link = next;
        }
        op = next;
    }
    run->pc = pc; run->executed = executed; run->scalar_immediates = scalars;
    const int flush_status = seq_flush(&s, top);
    return s.status != FA_RUNTIME_OK ? s.status : flush_status;
}

int fa_jit_execute_sequence(fa_JitProgram* program, const int32_t* pc_to_index,
                            size_t map_size, uint32_t* pc, size_t limit,
                            fa_Runtime* runtime, fa_Job* job,
                            size_t* executed, size_t* scalar_immediates) {
    if (!pc || !executed || !scalar_immediates) return FA_RUNTIME_ERR_INVALID_ARGUMENT;
    fa_SequenceRun run;
    memset(&run, 0, sizeof(run));
    run.program = program; run.pc_to_index = pc_to_index; run.map_size = map_size;
    run.runtime = runtime; run.job = job; run.limit = limit; run.pc = *pc;
    const int status = fa_sequence_run(&run);
    *pc = run.pc; *executed = run.executed; *scalar_immediates = run.scalar_immediates;
    return status;
}
