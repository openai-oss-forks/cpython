#include "Python.h"

#ifdef _Py_TIER2

#include "opcode.h"
#include "pycore_interp.h"
#include "pycore_code.h"            // _Py_GetBaseCodeUnit
#include "pycore_function.h"
#include "pycore_interpframe.h"
#include "pycore_object.h"          // _PyObject_XDecRefDelayed()
#include "pycore_opcode_metadata.h" // _PyOpcode_OpName[]
#include "pycore_opcode_utils.h"  // MAX_REAL_OPCODE
#include "pycore_optimizer.h"     // _Py_uop_analyze_and_optimize()
#include "pycore_pystate.h"       // _PyInterpreterState_GET()
#include "pycore_tuple.h"         // _PyTuple_FromArraySteal
#include "pycore_unicodeobject.h" // _PyUnicode_FromASCII
#include "pycore_uop_ids.h"
#include "pycore_jit.h"
#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>

#define NEED_OPCODE_METADATA
#include "pycore_uop_metadata.h" // Uop tables
#undef NEED_OPCODE_METADATA

#define _PyExecutorObject_CAST(op)  ((_PyExecutorObject *)(op))

static bool
can_compile_code(PyCodeObject *code)
{
    return code != (PyCodeObject *)&_Py_InitCleanup &&
           _PyCode_IsJITEligible(code) &&
           _PyCode_GetExecutor(code) == NULL;
}

static _PyExecutorObject *
make_executor_from_uops(_PyUOpInstruction *buffer, int length, const _PyBloomFilter *dependencies, PyCodeObject *code);

static int
link_executor(_PyExecutorObject *executor, const _PyBloomFilter *bloom);

static int
uop_optimize(_PyInterpreterFrame *frame, _Py_CODEUNIT *bytecode, _PyExecutorObject **executor_ptr);

// gh-137573: inlining this function causes stack overflows
Py_NO_INLINE int
_PyOptimizer_Optimize(_PyInterpreterFrame *frame, _PyExecutorObject **executor_ptr)
{
    PyInterpreterState *interp = _PyInterpreterState_GET();
    PyCodeObject *code = _PyFrame_GetCode(frame);
    assert(PyCode_Check(code));
    assert(_PyFrame_GetStackPointer(frame) == _PyFrame_Stackbase(frame));
    if (!interp->jit) {
        return 0;
    }
    if (!can_compile_code(code)) {
        return 0;
    }
#ifdef Py_GIL_DISABLED
    FT_MUTEX_LOCK(&interp->jit_mutex);
    if (!can_compile_code(code) || !_PyCode_BeginJIT(code)) {
        FT_MUTEX_UNLOCK(&interp->jit_mutex);
        return 0;
    }
#else
    assert(!interp->compiling);
    interp->compiling = true;
    if (!_PyCode_BeginJIT(code)) {
        interp->compiling = false;
        return 0;
    }
#endif
    uintptr_t instrumentation_version = FT_ATOMIC_LOAD_UINTPTR_ACQUIRE(code->_co_instrumentation_version);
    _PyExecutorObject *executor;
    int result = uop_optimize(frame, _PyFrame_GetBytecode(frame), &executor);
    if (result <= 0) {
        goto done;
    }
    assert(executor != NULL);
    bool publish = false;
    Py_BEGIN_CRITICAL_SECTION(code);
    FT_MUTEX_LOCK(&interp->executor_mutex);
    uintptr_t current_instrumentation_version = FT_ATOMIC_LOAD_UINTPTR_ACQUIRE(code->_co_instrumentation_version);
    if (_PyCode_GetJITCounter(code) == _Py_JIT_COUNTER_COMPILING &&
        _PyExecutor_IsValid(executor) &&
        instrumentation_version == current_instrumentation_version &&
        _PyCode_GetExecutor(code) == NULL)
    {
#ifdef Py_GIL_DISABLED
        // Frame entry acquires co_executor with _Py_XGetRef().
        _PyObject_SetMaybeWeakref((PyObject *)executor);
#endif
        _PyCode_DisableJIT(code);
        _PyCode_SetExecutor(code, (_PyExecutorObject *)Py_NewRef(executor));
        publish = true;
    }
    FT_MUTEX_UNLOCK(&interp->executor_mutex);
    Py_END_CRITICAL_SECTION();
    if (!publish || !_PyExecutor_IsValid(executor)) {
        _Py_ExecutorInvalidate(executor);
        Py_DECREF(executor);
        result = 0;
        goto done;
    }
    assert(_PyExecutor_IsValid(executor));
    *executor_ptr = executor;
    result = 1;
done:
    _PyCode_FinishJIT(code);
#ifdef Py_GIL_DISABLED
    FT_MUTEX_UNLOCK(&interp->jit_mutex);
#else
    interp->compiling = false;
#endif
    return result;
}

static _PyExecutorObject *
get_executor_lock_held(PyCodeObject *code, int offset)
{
    _PyExecutorObject *executor = _PyCode_GetExecutor(code);
    if (offset == 0 && executor != NULL) {
        return (_PyExecutorObject *)Py_NewRef(executor);
    }
    PyErr_SetString(PyExc_ValueError, "no executor at given byte offset");
    return NULL;
}

_PyExecutorObject *
_Py_GetExecutor(PyCodeObject *code, int offset)
{
    _PyExecutorObject *executor;
    Py_BEGIN_CRITICAL_SECTION(code);
    executor = get_executor_lock_held(code, offset);
    Py_END_CRITICAL_SECTION();
    return executor;
}

static PyObject *
is_valid(PyObject *self, PyObject *Py_UNUSED(ignored))
{
    return PyBool_FromLong(_PyExecutor_IsValid((_PyExecutorObject *)self));
}

///////////////////// Experimental UOp Optimizer /////////////////////

static void
executor_free(_PyExecutorObject *self)
{
#ifdef _Py_JIT
    _PyJIT_Free(self);
#endif
    Py_XDECREF(self->code_weakref);
    PyObject_Free(self);
}

static void executor_invalidate(_PyExecutorObject *executor);

static void
uop_dealloc(PyObject *op)
{
    _PyExecutorObject *self = _PyExecutorObject_CAST(op);
    assert(!_PyExecutor_IsValid(self));
    assert(self->bloom_array_idx == -1);
    executor_free(self);
}

const char *
_PyUOpName(int index)
{
    if (index < 0 || index > MAX_UOP_REGS_ID) {
        return NULL;
    }
    return _PyOpcode_uop_name[index];
}

#ifdef Py_DEBUG
void
_PyUOpPrint(const _PyUOpInstruction *uop)
{
    const char *name = _PyUOpName(uop->opcode);
    if (name == NULL) {
        printf("<uop %d>", uop->opcode);
    }
    else {
        printf("%s", name);
    }
    switch(uop->format) {
        case UOP_FORMAT_TARGET:
            printf(" (%d, target=%d, operand0=%#" PRIx64 ", operand1=%#" PRIx64,
                uop->oparg,
                uop->target,
                (uint64_t)uop->operand0,
                (uint64_t)uop->operand1);
            break;
        case UOP_FORMAT_JUMP:
            printf(" (%d, jump_target=%d, operand0=%#" PRIx64 ", operand1=%#" PRIx64,
                uop->oparg,
                uop->jump_target,
                (uint64_t)uop->operand0,
                (uint64_t)uop->operand1);
            break;
        default:
            printf(" (%d, Unknown format)", uop->oparg);
    }
    if (_PyUop_Flags[_PyUop_Uncached[uop->opcode]] & HAS_ERROR_FLAG) {
        printf(", error_target=%d", uop->error_target);
    }

    printf(")");
}
#endif

static Py_ssize_t
uop_len(PyObject *op)
{
    _PyExecutorObject *self = _PyExecutorObject_CAST(op);
    return self->code_size;
}

static PyObject *
uop_item(PyObject *op, Py_ssize_t index)
{
    _PyExecutorObject *self = _PyExecutorObject_CAST(op);
    Py_ssize_t len = uop_len(op);
    if (index < 0 || index >= len) {
        PyErr_SetNone(PyExc_IndexError);
        return NULL;
    }
    int opcode = self->uops[index].opcode;
    int base_opcode = _PyUop_Uncached[opcode];
    const char *name = _PyUOpName(base_opcode);
    if (name == NULL) {
        name = "<nil>";
    }
    PyObject *oname = _PyUnicode_FromASCII(name, strlen(name));
    if (oname == NULL) {
        return NULL;
    }
    PyObject *oparg = PyLong_FromUnsignedLong(self->uops[index].oparg);
    if (oparg == NULL) {
        Py_DECREF(oname);
        return NULL;
    }
    PyObject *target = PyLong_FromUnsignedLong(self->uops[index].target);
    if (target == NULL) {
        Py_DECREF(oparg);
        Py_DECREF(oname);
        return NULL;
    }
    PyObject *operand = PyLong_FromUnsignedLongLong(self->uops[index].operand0);
    if (operand == NULL) {
        Py_DECREF(target);
        Py_DECREF(oparg);
        Py_DECREF(oname);
        return NULL;
    }
    PyObject *args[4] = { oname, oparg, target, operand };
    return _PyTuple_FromArraySteal(args, 4);
}

PySequenceMethods uop_as_sequence = {
    .sq_length = uop_len,
    .sq_item = uop_item,
};

static PyObject *
get_jit_code(PyObject *self, PyObject *Py_UNUSED(ignored))
{
#ifndef _Py_JIT
    PyErr_SetString(PyExc_RuntimeError, "JIT support not enabled.");
    return NULL;
#else
    _PyExecutorObject *executor = _PyExecutorObject_CAST(self);
    if (executor->jit_code == NULL || executor->jit_size == 0) {
        Py_RETURN_NONE;
    }
    return PyBytes_FromStringAndSize(executor->jit_code, executor->jit_size);
#endif
}

static PyMethodDef uop_executor_methods[] = {
    { "is_valid", is_valid, METH_NOARGS, NULL },
    { "get_jit_code", get_jit_code, METH_NOARGS, NULL},
    { NULL, NULL },
};

PyTypeObject _PyUOpExecutor_Type = {
    PyVarObject_HEAD_INIT(&PyType_Type, 0)
    .tp_name = "uop_executor",
    .tp_basicsize = offsetof(_PyExecutorObject, uops),
    .tp_itemsize = 1,
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_DISALLOW_INSTANTIATION,
    .tp_dealloc = uop_dealloc,
    .tp_as_sequence = &uop_as_sequence,
    .tp_methods = uop_executor_methods,
};

/* TO DO -- Generate these tables */
static const uint16_t
_PyUOp_Replacements[MAX_UOP_ID + 1] = {
    [_ITER_JUMP_RANGE] = _GUARD_NOT_EXHAUSTED_RANGE,
    [_ITER_JUMP_LIST] = _GUARD_NOT_EXHAUSTED_LIST,
    [_ITER_JUMP_TUPLE] = _GUARD_NOT_EXHAUSTED_TUPLE,
    [_FOR_ITER] = _FOR_ITER_TIER_TWO,
    [_FOR_ITER_VIRTUAL] = _FOR_ITER_VIRTUAL_TIER_TWO,
    [_ITER_NEXT_LIST] = _ITER_NEXT_LIST_TIER_TWO,
    [_CHECK_PERIODIC_AT_END] = _TIER2_RESUME_CHECK,
    [_LOAD_BYTECODE] = _NOP,
    [_SEND_VIRTUAL] = _SEND_VIRTUAL_TIER_TWO,
    [_SEND_ASYNC_GEN] = _SEND_ASYNC_GEN_TIER_TWO,
};

#ifdef Py_DEBUG
#define DPRINTF(level, ...) \
    if (lltrace >= (level)) { printf(__VA_ARGS__); }
#else
#define DPRINTF(level, ...)
#endif

static inline int
add_uop(_PyUOpInstruction *buffer, int length, uint16_t opcode, uint16_t oparg,
        uint64_t operand, uint32_t target)
{
    memset(&buffer[length], 0, sizeof(buffer[length]));
    buffer[length].opcode = opcode;
    buffer[length].format = UOP_FORMAT_TARGET;
    buffer[length].target = target;
    buffer[length].oparg = oparg;
    buffer[length].operand0 = operand;
#ifdef Py_STATS
    buffer[length].execution_count = 0;
#endif
    return length + 1;
}

#ifdef Py_DEBUG
#define ADD_UOP(OPCODE, OPARG, OPERAND, TARGET) \
    do { \
        if (length >= buffer_size) { \
            goto done; \
        } \
        length = add_uop(buffer, length, (OPCODE), (OPARG), (OPERAND), (TARGET)); \
        if (lltrace >= 2) { \
            printf("%4d ADD_UOP: ", length); \
            _PyUOpPrint(&buffer[length - 1]); \
            printf("\n"); \
        } \
    } while (0)
#else
#define ADD_UOP(OPCODE, OPARG, OPERAND, TARGET) \
    do { \
        if (length >= buffer_size) { \
            goto done; \
        } \
        length = add_uop(buffer, length, (OPCODE), (OPARG), (OPERAND), (TARGET)); \
    } while (0)
#endif

static bool
opcode_is_instrumented(int opcode)
{
    return opcode >= MIN_INSTRUMENTED_OPCODE && opcode <= INSTRUMENTED_LINE;
}

static bool
call_needs_tier_two_bridge(int opcode)
{
    if (opcode == CALL || opcode == CALL_KW) {
        return true;
    }
    const struct opcode_macro_expansion *expansion = &_PyOpcode_macro_expansion[opcode];
    for (int i = 0; i < expansion->nuops; i++) {
        if (expansion->uops[i].uop == _PUSH_FRAME) {
            return true;
        }
    }
    return false;
}

static bool
is_implicit_python_call(int opcode)
{
    return opcode == BINARY_OP_SUBSCR_GETITEM ||
           opcode == LOAD_ATTR_PROPERTY ||
           opcode == LOAD_ATTR_GETATTRIBUTE_OVERRIDDEN;
}

static void
decode_instruction(PyCodeObject *code, _Py_CODEUNIT *instructions, int offset,
                   int *opcode_out, int *oparg_out, int *actual_offset_out, int *next_offset_out)
{
    int opcode;
    int oparg = 0;
    do {
        assert(offset < Py_SIZE(code));
        opcode = instructions[offset].op.code;
        oparg = (oparg << 8) | instructions[offset].op.arg;
        offset++;
    } while (opcode == EXTENDED_ARG);
    int next_offset = offset + _PyOpcode_Caches[_PyOpcode_Deopt[opcode]];
    assert(next_offset <= Py_SIZE(code));
    *opcode_out = opcode;
    *oparg_out = oparg;
    *actual_offset_out = offset - 1;
    *next_offset_out = next_offset;
}

static int
find_entry_resume(PyCodeObject *code, _Py_CODEUNIT *instructions)
{
    int code_len = (int)Py_SIZE(code);
    for (int offset = 0; offset < code_len;) {
        int opcode;
        int actual_offset;
        int oparg;
        int next_offset;
        decode_instruction(code, instructions, offset, &opcode, &oparg, &actual_offset, &next_offset);
        (void)actual_offset;
        if (opcode_is_instrumented(opcode)) {
            return -1;
        }
        int base_opcode = _PyOpcode_Deopt[opcode];
        if (base_opcode == RESUME) {
            return (oparg & RESUME_OPARG_LOCATION_MASK) == RESUME_AT_FUNC_START ? offset : -1;
        }
        if (base_opcode != MAKE_CELL && base_opcode != COPY_FREE_VARS) {
            return -1;
        }
        offset = next_offset;
    }
    return -1;
}

static int
estimate_uop_buffer_length(PyCodeObject *code, _Py_CODEUNIT *instructions)
{
    int code_len = (int)Py_SIZE(code);
    if (!_PyCode_IsJITEligible(code) || find_entry_resume(code, instructions) < 0) {
        return 0;
    }
    int length = 1;  // _START_EXECUTOR
    for (int start_offset = 0, next_offset = 0; start_offset < code_len; start_offset = next_offset) {
        int opcode;
        int actual_offset;
        int oparg;
        decode_instruction(code, instructions, start_offset, &opcode, &oparg, &actual_offset, &next_offset);
        (void)actual_offset;
        int base_opcode = _PyOpcode_Deopt[opcode];
        // _CHECK_VALIDITY, _SET_IP, and at most one block-ending jump.
        int growth = 3;
        if (opcode_is_instrumented(opcode)) {
            growth += 1;  // _DEOPT
        }
        else if (base_opcode == RESUME) {
            growth += 1;
        }
        else if ((base_opcode == CALL || base_opcode == CALL_KW) &&
                 call_needs_tier_two_bridge(opcode))
        {
            growth += 2;  // Call bridge and resume check.
        }
        else if (OPCODE_HAS_JUMP(base_opcode)) {
            const struct opcode_macro_expansion *expansion = &_PyOpcode_macro_expansion[opcode];
            growth += Py_MAX(expansion->nuops, 1);
        }
        else {
            const struct opcode_macro_expansion *expansion = &_PyOpcode_macro_expansion[opcode];
            if (expansion->nuops <= 0) {
                growth += 1;  // _DEOPT
            }
            else {
                growth += expansion->nuops;
            }
        }
        if (length > INT_MAX - growth) {
            PyErr_NoMemory();
            return -1;
        }
        length += growth + IS_RETURN_OPCODE(base_opcode);
    }
    if (length > UINT16_MAX / 3) {
        return 0;
    }
    return length * 3;
}

static inline void
mark_block(uint8_t *block_starts, int code_len, int offset)
{
    if (offset >= 0 && offset < code_len) {
        block_starts[offset] = 1;
    }
}

static bool
is_for_iter_test(int uop)
{
    return uop == _FOR_ITER_TIER_TWO ||
           uop == _FOR_ITER_VIRTUAL_TIER_TWO ||
           uop == _ITER_NEXT_INLINE ||
           uop == _GUARD_NOT_EXHAUSTED_LIST ||
           uop == _GUARD_NOT_EXHAUSTED_TUPLE ||
           uop == _GUARD_NOT_EXHAUSTED_RANGE;
}

static void
find_block_starts(PyCodeObject *code, _Py_CODEUNIT *instructions, uint8_t *block_starts)
{
    int code_len = (int)Py_SIZE(code);
    memset(block_starts, 0, (size_t)code_len);
    mark_block(block_starts, code_len, 0);
    for (int start_offset = 0, next_offset = 0; start_offset < code_len; start_offset = next_offset) {
        int opcode;
        int actual_offset;
        int oparg;
        decode_instruction(code, instructions, start_offset, &opcode, &oparg, &actual_offset, &next_offset);
        (void)actual_offset;
        if (opcode_is_instrumented(opcode)) {
            continue;
        }
        int base_opcode = _PyOpcode_Deopt[opcode];
        if (IS_CONDITIONAL_JUMP_OPCODE(base_opcode)) {
            mark_block(block_starts, code_len, next_offset);
            mark_block(block_starts, code_len, next_offset + oparg);
        }
        else if (base_opcode == JUMP_FORWARD) {
            mark_block(block_starts, code_len, next_offset);
            mark_block(block_starts, code_len, next_offset + oparg);
        }
        else if (base_opcode == JUMP_BACKWARD ||
                 base_opcode == JUMP_BACKWARD_NO_INTERRUPT)
        {
            mark_block(block_starts, code_len, next_offset);
            mark_block(block_starts, code_len, next_offset - oparg);
        }
        else if (base_opcode == FOR_ITER) {
            mark_block(block_starts, code_len, next_offset);
            // FOR_ITER's target is END_FOR; tier 2 jumps to POP_ITER.
            mark_block(block_starts, code_len, next_offset + oparg + 1);
        }
        else if (base_opcode == CALL || base_opcode == CALL_KW ||
                 is_implicit_python_call(opcode) ||
                 base_opcode == CALL_FUNCTION_EX ||
                 IS_SCOPE_EXIT_OPCODE(base_opcode))
        {
            mark_block(block_starts, code_len, next_offset);
        }
    }
}

enum {
    BLOCK_UNSEEN = -1,
    BLOCK_QUEUED = -2,
};

static bool
enqueue_block(int offset, int code_len, const uint8_t *block_starts, int *block_uop_index, int *queue, int *queue_tail)
{
    if (offset < 0 || offset >= code_len || !block_starts[offset]) {
        return false;
    }
    if (block_uop_index[offset] == BLOCK_UNSEEN) {
        assert(*queue_tail < code_len);
        block_uop_index[offset] = BLOCK_QUEUED;
        queue[(*queue_tail)++] = offset;
    }
    return true;
}

#define ADD_CFG_JUMP(OPCODE, OPARG, OPERAND, TARGET, ERROR_TARGET) \
    do { \
        ADD_UOP((OPCODE), (OPARG), (OPERAND), (TARGET)); \
        assert((TARGET) >= 0 && (TARGET) <= UINT16_MAX); \
        assert((ERROR_TARGET) >= 0 && (ERROR_TARGET) <= UINT16_MAX); \
        buffer[length - 1].format = UOP_FORMAT_JUMP; \
        buffer[length - 1].jump_target = (uint16_t)(TARGET); \
        buffer[length - 1].error_target = (uint16_t)(ERROR_TARGET); \
    } while (0)

// Translate reachable bytecode blocks into one flat uop CFG.
static int
translate_bytecode_to_uops(PyCodeObject *code, _Py_CODEUNIT *instructions, _PyUOpInstruction *buffer, int buffer_size, _PyBloomFilter *dependencies)
{
    int resume_offset = find_entry_resume(code, instructions);
    assert(resume_offset >= 0);
    int length = 0;
    int result = 0;

#ifdef Py_DEBUG
    char *python_lltrace = Py_GETENV("PYTHON_LLTRACE");
    int lltrace = 0;
    if (python_lltrace != NULL && *python_lltrace >= '0') {
        lltrace = *python_lltrace - '0';
    }
#endif

    int code_len = (int)Py_SIZE(code);
    uint8_t *block_starts = PyMem_Malloc((size_t)code_len);
    int *block_uop_index = PyMem_Malloc((size_t)code_len * sizeof(*block_uop_index));
    int *queue = PyMem_Malloc((size_t)code_len * sizeof(*queue));
    if (block_starts == NULL || block_uop_index == NULL || queue == NULL) {
        PyErr_NoMemory();
        result = -1;
        goto done;
    }
    find_block_starts(code, instructions, block_starts);
    for (int i = 0; i < code_len; i++) {
        block_uop_index[i] = BLOCK_UNSEEN;
    }
    int queue_head = 0;
    int queue_tail = 0;
    if (!enqueue_block(0, code_len, block_starts, block_uop_index, queue, &queue_tail)) {
        Py_UNREACHABLE();
    }
    _Py_BloomFilter_Add(dependencies, code);
    DPRINTF(2, "Optimizing %s (%s:%d) as a method\n", PyUnicode_AsUTF8(code->co_qualname), PyUnicode_AsUTF8(code->co_filename), code->co_firstlineno);

    ADD_UOP(_START_EXECUTOR, 0, 0, 0);
    while (queue_head < queue_tail) {
        int block_offset = queue[queue_head++];
        assert(block_uop_index[block_offset] == BLOCK_QUEUED);
        block_uop_index[block_offset] = length;
        for (int start_offset = block_offset, next_offset = block_offset;;
             start_offset = next_offset)
        {
            int opcode;
            int actual_offset;
            int oparg;
            decode_instruction(code, instructions, start_offset, &opcode, &oparg, &actual_offset, &next_offset);

            ADD_UOP(_CHECK_VALIDITY, 0, 0, start_offset);
            ADD_UOP(_SET_IP, 0, start_offset, start_offset);
            DPRINTF(3, "%d: %s(%d)\n", start_offset, _PyOpcode_OpName[opcode], oparg);

            if (opcode_is_instrumented(opcode)) {
                OPT_UNSUPPORTED_OPCODE(opcode);
                ADD_UOP(_DEOPT, 0, 0, start_offset);
                break;
            }
            int base_opcode = _PyOpcode_Deopt[opcode];
            if (base_opcode == RESUME) {
                if (start_offset != resume_offset ||
                    (oparg & RESUME_OPARG_LOCATION_MASK) != RESUME_AT_FUNC_START)
                {
                    ADD_UOP(_DEOPT, 0, 0, start_offset);
                    break;
                }
                ADD_UOP(_TIER2_RESUME_CHECK, 0, 0, start_offset);
            }
            else if (IS_CONDITIONAL_JUMP_OPCODE(base_opcode)) {
                int guard;
                switch (base_opcode) {
                    case POP_JUMP_IF_FALSE:
                        guard = _GUARD_IS_TRUE_POP;
                        break;
                    case POP_JUMP_IF_TRUE:
                        guard = _GUARD_IS_FALSE_POP;
                        break;
                    case POP_JUMP_IF_NONE:
                        guard = _GUARD_IS_NOT_NONE_POP;
                        break;
                    case POP_JUMP_IF_NOT_NONE:
                        guard = _GUARD_IS_NONE_POP;
                        break;
                    default:
                        Py_UNREACHABLE();
                }
                int target = next_offset + oparg;
                ADD_CFG_JUMP(guard, 0, 0, target, start_offset);
                ADD_CFG_JUMP(_JUMP, 0, 0, next_offset, start_offset);
                if (!enqueue_block(target, code_len, block_starts, block_uop_index, queue, &queue_tail) ||
                    !enqueue_block(next_offset, code_len, block_starts, block_uop_index, queue, &queue_tail))
                {
                    goto done;
                }
                break;
            }
            else if (base_opcode == JUMP_FORWARD ||
                     base_opcode == JUMP_BACKWARD ||
                     base_opcode == JUMP_BACKWARD_NO_INTERRUPT)
            {
                if (base_opcode == JUMP_BACKWARD) {
                    ADD_UOP(_CHECK_PERIODIC, 0, 0, start_offset);
                }
                int target = base_opcode == JUMP_FORWARD ? next_offset + oparg : next_offset - oparg;
                ADD_CFG_JUMP(_JUMP, 0, 0, target, start_offset);
                if (!enqueue_block(target, code_len, block_starts, block_uop_index, queue, &queue_tail)) {
                    goto done;
                }
                break;
            }
            else if (opcode == CALL_ALLOC_AND_ENTER_INIT) {
                _PyCallCache *cache = (_PyCallCache *)&instructions[actual_offset + 1];
                uint32_t type_version = read_u32(cache->func_version);
                ADD_UOP(_CALL_INIT_TIER_TWO, oparg, 0, start_offset);
                buffer[length - 1].operand0 = (uint64_t)type_version << 32;
                ADD_UOP(_TIER2_RESUME_CHECK, 0, 0, next_offset);
                ADD_CFG_JUMP(_JUMP, 0, 0, next_offset, start_offset);
                if (!enqueue_block(next_offset, code_len, block_starts, block_uop_index, queue, &queue_tail)) {
                    goto done;
                }
                break;
            }
            else if ((base_opcode == CALL || base_opcode == CALL_KW) &&
                     call_needs_tier_two_bridge(opcode))
            {
                int call_uop = base_opcode == CALL ? _CALL_TIER_TWO : _CALL_KW_TIER_TWO;
                ADD_UOP(call_uop, oparg, 0, start_offset);
                uint32_t func_version = 0;
                if (opcode == CALL_PY_EXACT_ARGS ||
                    opcode == CALL_PY_GENERAL || opcode == CALL_KW_PY)
                {
                    _PyCallCache *cache = (_PyCallCache *)&instructions[actual_offset + 1];
                    func_version = read_u32(cache->func_version);
                }
                buffer[length - 1].operand0 = (uint64_t)(next_offset - start_offset) |
                                              ((uint64_t)func_version << 32);
                ADD_UOP(_TIER2_RESUME_CHECK, 0, 0, next_offset);
                if (next_offset >= code_len) {
                    goto done;
                }
                ADD_CFG_JUMP(_JUMP, 0, 0, next_offset, start_offset);
                if (!enqueue_block(next_offset, code_len, block_starts, block_uop_index, queue, &queue_tail)) {
                    goto done;
                }
                break;
            }
            else if (opcode == BINARY_OP_SUBSCR_GETITEM) {
                _PyBinaryOpCache *cache = (_PyBinaryOpCache *)&instructions[actual_offset + 1];
                uint32_t func_version = read_u32(cache->external_cache);
                ADD_UOP(_BINARY_OP_SUBSCR_TIER_TWO, oparg, 0, start_offset);
                buffer[length - 1].operand0 = (uint64_t)func_version << 32;
                ADD_UOP(_TIER2_RESUME_CHECK, 0, 0, next_offset);
                ADD_CFG_JUMP(_JUMP, 0, 0, next_offset, start_offset);
                if (!enqueue_block(next_offset, code_len, block_starts, block_uop_index, queue, &queue_tail)) {
                    goto done;
                }
                break;
            }
            else if (opcode == LOAD_ATTR_PROPERTY ||
                     opcode == LOAD_ATTR_GETATTRIBUTE_OVERRIDDEN)
            {
                _PyLoadMethodCache *cache = (_PyLoadMethodCache *)&instructions[actual_offset + 1];
                uint32_t type_version = read_u32(cache->type_version);
                uint32_t func_version = read_u32(cache->keys_version);
#ifdef Py_GIL_DISABLED
                PyObject *func = NULL;
#else
                PyObject *func = (PyObject *)(uintptr_t)read_u64(cache->descr);
#endif
                ADD_UOP(_GUARD_TYPE_VERSION, oparg, type_version, start_offset);
                int load_uop = opcode == LOAD_ATTR_PROPERTY ? _LOAD_ATTR_PROPERTY_TIER_TWO : _LOAD_ATTR_GETATTRIBUTE_OVERRIDDEN_TIER_TWO;
                ADD_UOP(load_uop, oparg, 0, start_offset);
                buffer[length - 1].operand0 = (uint64_t)(uint32_t)(next_offset - start_offset) |
                                              ((uint64_t)func_version << 32);
                buffer[length - 1].operand1 = (uintptr_t)func;
                ADD_UOP(_TIER2_RESUME_CHECK, 0, 0, next_offset);
                ADD_CFG_JUMP(_JUMP, 0, 0, next_offset, start_offset);
                if (!enqueue_block(next_offset, code_len, block_starts, block_uop_index, queue, &queue_tail)) {
                    goto done;
                }
                break;
            }
            else if (base_opcode == CALL_FUNCTION_EX) {
                ADD_UOP(_DEOPT, 0, 0, start_offset);
                break;
            }
            else {
                const struct opcode_macro_expansion *expansion = &_PyOpcode_macro_expansion[opcode];
                bool unsupported = expansion->nuops <= 0;
                for (int i = 0; !unsupported && i < expansion->nuops; i++) {
                    int uop = expansion->uops[i].uop;
                    if (expansion->uops[i].size == OPARG_REPLACED) {
                        uop = _PyUOp_Replacements[uop];
                    }
                    unsupported = uop == 0 || uop == _PUSH_FRAME ||
                        uop == _RETURN_GENERATOR || uop == _YIELD_VALUE ||
                        uop == _FOR_ITER_GEN_FRAME;
                }
                if (unsupported) {
                    OPT_UNSUPPORTED_OPCODE(opcode);
                    ADD_UOP(_DEOPT, 0, 0, start_offset);
                    break;
                }
                int orig_oparg = oparg;
                for (int i = 0; i < expansion->nuops; i++) {
                    int original_uop = expansion->uops[i].uop;
                    int uop = original_uop;
                    uint64_t operand = 0;
                    int uoparg = orig_oparg;
                    int target = original_uop == _CHECK_PERIODIC_AT_END ? next_offset : start_offset;
                    int offset = expansion->uops[i].offset + 1;
                    switch (expansion->uops[i].size) {
                        case OPARG_SIMPLE:
                            break;
                        case OPARG_CACHE_1:
                            operand = read_u16(&instructions[actual_offset + offset].cache);
                            break;
                        case OPARG_CACHE_2:
                            operand = read_u32(&instructions[actual_offset + offset].cache);
                            break;
                        case OPARG_CACHE_4:
                            operand = read_u64(&instructions[actual_offset + offset].cache);
                            break;
                        case OPARG_TOP:
                            uoparg = orig_oparg >> 4;
                            break;
                        case OPARG_BOTTOM:
                            uoparg = orig_oparg & 0xF;
                            break;
                        case OPARG_SAVE_RETURN_OFFSET:
                            uoparg = offset;
                            break;
                        case OPARG_REPLACED:
                            uop = _PyUOp_Replacements[uop];
                            assert(uop != 0);
                            if (uop == _TIER2_RESUME_CHECK) {
                                assert(actual_offset > 0);
                                if (instructions[actual_offset - 1].op.code == LOAD_SPECIAL) {
                                    uop = _NOP;
                                }
                            }
                            break;
                        case OPERAND1_1:
                            assert(length > 0 && buffer[length - 1].opcode == uop);
                            buffer[length - 1].operand1 = read_u16(&instructions[actual_offset + offset].cache);
                            continue;
                        case OPERAND1_2:
                            assert(length > 0 && buffer[length - 1].opcode == uop);
                            buffer[length - 1].operand1 = read_u32(&instructions[actual_offset + offset].cache);
                            continue;
                        case OPERAND1_4:
                            assert(length > 0 && buffer[length - 1].opcode == uop);
                            buffer[length - 1].operand1 = read_u64(&instructions[actual_offset + offset].cache);
                            continue;
                        default:
                            Py_FatalError("garbled expansion");
                    }

                    if (uop == _NOP) {
                        continue;
                    }
                    if (uop == _BINARY_OP_INPLACE_ADD_UNICODE) {
                        assert(i + 1 == expansion->nuops);
                        _Py_CODEUNIT *next = &instructions[next_offset];
                        assert(next->op.code == STORE_FAST);
                        operand = next->op.arg;
                    }
                    if (is_for_iter_test(uop)) {
                        target = next_offset + orig_oparg + 1;
                        ADD_CFG_JUMP(uop, uoparg, operand, target, start_offset);
                    }
                    else {
                        ADD_UOP(uop, uoparg, operand, target);
                    }
                }
                if (base_opcode == FOR_ITER) {
                    int target = next_offset + oparg + 1;
                    ADD_CFG_JUMP(_JUMP, 0, 0, next_offset, start_offset);
                    if (!enqueue_block(next_offset, code_len, block_starts, block_uop_index, queue, &queue_tail) ||
                        !enqueue_block(target, code_len, block_starts, block_uop_index, queue, &queue_tail))
                    {
                        goto done;
                    }
                    break;
                }
                if (IS_RETURN_OPCODE(base_opcode)) {
                    ADD_UOP(_DYNAMIC_EXIT, 0, 0, start_offset);
                    break;
                }
            }

            if (next_offset >= code_len) {
                goto done;
            }
            if (block_starts[next_offset]) {
                ADD_CFG_JUMP(_JUMP, 0, 0, next_offset, start_offset);
                if (!enqueue_block(next_offset, code_len, block_starts, block_uop_index, queue, &queue_tail)) {
                    goto done;
                }
                break;
            }
        }
    }

    if (length > UINT16_MAX) {
        goto done;
    }
    for (int i = 0; i < length; i++) {
        if (buffer[i].format != UOP_FORMAT_JUMP) {
            continue;
        }
        int target_offset = buffer[i].jump_target;
        if (target_offset < 0 || target_offset >= code_len ||
            block_uop_index[target_offset] < 0 ||
            block_uop_index[target_offset] > UINT16_MAX) {
            goto done;
        }
        buffer[i].jump_target = (uint16_t)block_uop_index[target_offset];
    }
    result = length;
done:
    PyMem_Free(block_starts);
    PyMem_Free(block_uop_index);
    PyMem_Free(queue);
    OPT_HIST(length, trace_length_hist);
    return result;
}

#undef ADD_CFG_JUMP
#undef ADD_UOP
#undef DPRINTF

#ifndef Py_GIL_DISABLED

#define MAX_INLINE_CODE_SIZE 512
#define MAX_INLINE_BUDGET 4096
#define MIN_INLINE_BUFFER_SIZE 4096

typedef struct {
    _PyUOpInstruction *instruction;
    int target;
} UOpInlineEdge;

typedef enum {
    INLINE_NONE,
    INLINE_CALL,
    INLINE_INIT,
    INLINE_PROPERTY,
    INLINE_GETATTRIBUTE,
    INLINE_SUBSCRIPT,
} InlineKind;

static InlineKind
inline_kind(int opcode)
{
    switch (opcode) {
        case _CALL_TIER_TWO:
        case _CALL_KW_TIER_TWO:
            return INLINE_CALL;
        case _CALL_INIT_TIER_TWO:
            return INLINE_INIT;
        case _LOAD_ATTR_PROPERTY_TIER_TWO:
            return INLINE_PROPERTY;
        case _LOAD_ATTR_GETATTRIBUTE_OVERRIDDEN_TIER_TWO:
            return INLINE_GETATTRIBUTE;
        case _BINARY_OP_SUBSCR_TIER_TWO:
            return INLINE_SUBSCRIPT;
        default:
            return INLINE_NONE;
    }
}

// Number of uops emitted around the callee body. The callee's _START_EXECUTOR
// is not copied.
static int
inline_overhead(InlineKind kind)
{
    switch (kind) {
        case INLINE_CALL:
            return 8;
        case INLINE_INIT:
            return 11;
        case INLINE_PROPERTY:
        case INLINE_GETATTRIBUTE:
        case INLINE_SUBSCRIPT:
            return 5;
        case INLINE_NONE:
            Py_UNREACHABLE();
    }
    Py_UNREACHABLE();
}

static void
copy_uninlined_site(_PyUOpInstruction *output, const _PyUOpInstruction *input, InlineKind kind)
{
    assert(kind != INLINE_NONE);
    *output = *input;
    // Function pointers and feedback versions are optimizer-only. The explicit
    // call bridge still needs its return offset.
    output->operand0 = kind == INLINE_CALL ? (uint32_t)input->operand0 : 0;
    output->operand1 = 0;
}

static bool
inlineable_function(PyFunctionObject *func, int budget)
{
    PyCodeObject *code = (PyCodeObject *)func->func_code;
    int size = (int)Py_SIZE(code);
    return _PyCode_IsJITEligible(code) &&
           func->vectorcall == _PyFunction_Vectorcall &&
           _PyFunction_IsVersionValid(func->func_version) &&
           size <= MAX_INLINE_CODE_SIZE && size <= budget;
}

// On success, return the inlinee length and transfer ownership of its uop
// buffer through `uops_out`. Return 0 if the function cannot be translated,
// or -1 on error.
static int
translate_inlinee(PyCodeObject *code, _PyBloomFilter *dependencies, _PyUOpInstruction **uops_out)
{
    *uops_out = NULL;
    _Py_CODEUNIT *bytecode = _PyCode_CODE(code);
    int capacity = estimate_uop_buffer_length(code, bytecode);
    if (capacity <= 0) {
        return capacity;
    }
    _PyUOpInstruction *uops = PyMem_Malloc((size_t)capacity * sizeof(*uops));
    if (uops == NULL) {
        PyErr_NoMemory();
        return -1;
    }
    int length = translate_bytecode_to_uops(code, bytecode, uops, capacity, dependencies);
    if (length <= 0) {
        PyMem_Free(uops);
        return length;
    }
    *uops_out = uops;
    return length;
}

static int
inline_method_calls(
    _PyUOpInstruction *input, int length,
    _PyUOpInstruction *output, int output_capacity,
    int *budget, _PyBloomFilter *dependencies, bool *did_inline)
{
    uint16_t *index_map = PyMem_Malloc((size_t)(length + 1) * sizeof(*index_map));
    UOpInlineEdge *edges = PyMem_Malloc((size_t)output_capacity * sizeof(*edges));
    int result = -1;
    if (index_map == NULL || edges == NULL) {
        PyErr_NoMemory();
        goto done;
    }

    int output_length = 0;
    int edge_count = 0;
    *did_inline = false;
    for (int i = 0; i < length; i++) {
        if (output_length >= output_capacity || output_length > UINT16_MAX) {
            goto too_large;
        }
        index_map[i] = (uint16_t)output_length;
        _PyUOpInstruction *site = &input[i];
        InlineKind kind = inline_kind(site->opcode);
        PyFunctionObject *func = kind == INLINE_NONE ? NULL : (PyFunctionObject *)(uintptr_t)site->operand1;
        if (kind == INLINE_NONE || func == NULL || !inlineable_function(func, *budget)) {
            if (kind == INLINE_NONE) {
                output[output_length] = *site;
            }
            else {
                copy_uninlined_site(&output[output_length], site, kind);
            }
            if (site->format == UOP_FORMAT_JUMP) {
                assert(edge_count < output_capacity);
                edges[edge_count++] = (UOpInlineEdge){
                    .instruction = &output[output_length],
                    .target = site->jump_target,
                };
            }
            output_length++;
            continue;
        }

        assert(site->format == UOP_FORMAT_TARGET);
        PyCodeObject *callee_code = (PyCodeObject *)func->func_code;
        _PyUOpInstruction *callee_uops;
        int callee_length = translate_inlinee(callee_code, dependencies, &callee_uops);
        if (callee_length < 0) {
            goto done;
        }
        int overhead = inline_overhead(kind);
        int inline_length = overhead + callee_length - 1;
        int remaining_input = length - i - 1;
        if (callee_length <= 1 || inline_length > output_capacity - output_length - remaining_input) {
            PyMem_Free(callee_uops);
            copy_uninlined_site(&output[output_length++], site, kind);
            continue;
        }

        uint32_t feedback_version = (uint32_t)(site->operand0 >> 32);
        assert((uint32_t)site->operand0 <= UINT16_MAX);
        uint16_t return_offset = (uint16_t)(uint32_t)site->operand0;
        if (kind != INLINE_INIT) {
            assert(feedback_version == 0 || feedback_version == func->func_version);
        }
        uint32_t target = site->target;
        int inline_start = output_length;
#define EMIT_INLINE(OPCODE, OPARG, OPERAND0) \
        output[output_length++] = (_PyUOpInstruction){ \
            .opcode = (OPCODE), \
            .oparg = (OPARG), \
            .format = UOP_FORMAT_TARGET, \
            .target = target, \
            .operand0 = (OPERAND0), \
        }
        switch (kind) {
            case INLINE_INIT:
                EMIT_INLINE(_CHECK_PEP_523, 0, 0);
                EMIT_INLINE(_CHECK_OBJECT, site->oparg, feedback_version);
                EMIT_INLINE(_CHECK_RECURSION_REMAINING, 0, 0);
                EMIT_INLINE(_ALLOCATE_OBJECT, site->oparg, 0);
                EMIT_INLINE(_CREATE_INIT_FRAME, site->oparg, 0);
                EMIT_INLINE(_PUSH_FRAME, 0, 0);
                break;
            case INLINE_PROPERTY:
            case INLINE_GETATTRIBUTE: {
                int frame_opcode = kind == INLINE_PROPERTY ? _LOAD_ATTR_PROPERTY_FRAME : _LOAD_ATTR_GETATTRIBUTE_OVERRIDDEN_FRAME;
                EMIT_INLINE(_CHECK_PEP_523, 0, 0);
                EMIT_INLINE(frame_opcode, site->oparg, feedback_version);
                output[output_length - 1].operand1 = (uintptr_t)func;
                EMIT_INLINE(_SAVE_RETURN_OFFSET, return_offset, 0);
                EMIT_INLINE(_PUSH_FRAME, 0, 0);
                break;
            }
            case INLINE_SUBSCRIPT:
                EMIT_INLINE(_CHECK_PEP_523, 0, 0);
                EMIT_INLINE(_BINARY_OP_SUBSCR_CHECK_FUNC_INLINE, 0, feedback_version);
                EMIT_INLINE(_BINARY_OP_SUBSCR_INIT_CALL, 0, 0);
                EMIT_INLINE(_PUSH_FRAME, 0, 0);
                break;
            case INLINE_CALL:
                EMIT_INLINE(_CHECK_PEP_523, 0, 0);
                if (feedback_version != 0) {
                    int check_opcode = site->opcode == _CALL_TIER_TWO ? _CHECK_FUNCTION_VERSION : _CHECK_FUNCTION_VERSION_KW;
                    EMIT_INLINE(check_opcode, site->oparg, feedback_version);
                }
                else {
                    EMIT_INLINE(_CHECK_FUNCTION_VERSION_INLINE, 0, func->func_version);
                    output[output_length - 1].operand1 = (uintptr_t)func;
                }
                EMIT_INLINE(_CHECK_STACK_SPACE_OPERAND, 0, callee_code->co_framesize);
                EMIT_INLINE(_CHECK_RECURSION_REMAINING, 0, 0);
                int frame_opcode = site->opcode == _CALL_TIER_TWO ? _PY_FRAME_GENERAL : _PY_FRAME_KW;
                EMIT_INLINE(frame_opcode, site->oparg, 0);
                EMIT_INLINE(_SAVE_RETURN_OFFSET, return_offset, 0);
                EMIT_INLINE(_PUSH_FRAME, 0, 0);
                break;
            case INLINE_NONE:
                Py_UNREACHABLE();
        }
        int entry_jump = output_length++;
        int shim_start = -1;
        if (kind == INLINE_INIT) {
            shim_start = output_length;
            EMIT_INLINE(_EXIT_INIT_CHECK, 0, 0);
            output[output_length - 1].target = 0;
            EMIT_INLINE(_MAKE_HEAP_SAFE, 0, 0);
            EMIT_INLINE(_RETURN_VALUE, 0, 0);
            assert(edge_count < output_capacity);
            output[output_length] = (_PyUOpInstruction){
                .opcode = _JUMP,
                .format = UOP_FORMAT_JUMP,
            };
            edges[edge_count++] = (UOpInlineEdge){
                .instruction = &output[output_length++],
                .target = i + 1,
            };
        }
        int body_start = output_length;
        assert(body_start - inline_start == overhead);
        output[entry_jump] = (_PyUOpInstruction){
            .opcode = _JUMP,
            .format = UOP_FORMAT_JUMP,
            .jump_target = (uint16_t)body_start,
        };
#undef EMIT_INLINE

        assert(callee_uops[0].opcode == _START_EXECUTOR);
        for (int j = 1; j < callee_length; j++) {
            _PyUOpInstruction inst = callee_uops[j];
            if (inst.opcode == _DYNAMIC_EXIT) {
                inst = (_PyUOpInstruction){
                    .opcode = _JUMP,
                    .format = UOP_FORMAT_JUMP,
                };
                if (kind == INLINE_INIT) {
                    inst.jump_target = (uint16_t)shim_start;
                }
                else {
                    assert(edge_count < output_capacity);
                    edges[edge_count++] = (UOpInlineEdge){
                        .instruction = &output[output_length],
                        .target = i + 1,
                    };
                }
            }
            else if (inst.format == UOP_FORMAT_JUMP) {
                assert(inst.jump_target > 0 && inst.jump_target < callee_length);
                inst.jump_target = (uint16_t)(body_start + inst.jump_target - 1);
            }
            output[output_length++] = inst;
        }
        PyMem_Free(callee_uops);
        _Py_BloomFilter_Add(dependencies, func);
        *budget -= (int)Py_SIZE(callee_code);
        *did_inline = true;
    }
    if (output_length > UINT16_MAX) {
        goto too_large;
    }
    index_map[length] = (uint16_t)output_length;
    for (int i = 0; i < edge_count; i++) {
        int target = edges[i].target;
        if (target < 0 || target > length) {
            goto too_large;
        }
        edges[i].instruction->jump_target = index_map[target];
    }
    result = output_length;
    goto done;

too_large:
    result = 0;

done:
    PyMem_Free(index_map);
    PyMem_Free(edges);
    return result;
}

#endif  // !Py_GIL_DISABLED

#define UNSET_BIT(array, bit) (array[(bit)>>5] &= ~(1<<((bit)&31)))
#define SET_BIT(array, bit) (array[(bit)>>5] |= (1<<((bit)&31)))
#define BIT_IS_SET(array, bit) (array[(bit)>>5] & (1<<((bit)&31)))

/* The number of cached registers at any exit (`EXIT_IF` or `DEOPT_IF`)
 * This is the number of cached at entries at start, unless the uop is
 * marked as `exit_depth_is_output` in which case it is the number of
 * cached entries at the end */
static int
get_cached_entries_for_side_exit(_PyUOpInstruction *inst)
{
    // Maybe add another generated table for this?
    int base_opcode = _PyUop_Uncached[inst->opcode];
    assert(base_opcode != 0);
    for (int i = 0; i <= MAX_CACHED_REGISTER; i++) {
        const _PyUopTOSentry *entry = &_PyUop_Caching[base_opcode].entries[i];
        if (entry->opcode == inst->opcode) {
            return entry->exit;
        }
    }
    Py_UNREACHABLE();
}

static void
make_exit(_PyUOpInstruction *inst, int opcode, int target)
{
    assert(opcode > MAX_UOP_ID && opcode <= MAX_UOP_REGS_ID);
    assert(target >= 0);
    inst->opcode = opcode;
    inst->oparg = 0;
    inst->operand0 = 0;
    inst->format = UOP_FORMAT_TARGET;
    inst->target = target;
    inst->operand1 = 0;
#ifdef Py_STATS
    inst->execution_count = 0;
#endif
}

// Convert implicit exits, errors, and deopts into explicit uops.
static int
prepare_for_execution(_PyUOpInstruction *buffer, int length, int capacity)
{
    assert(length > 0);
    assert(length <= capacity);
    int32_t current_jump = -1;
    int32_t current_jump_target = -1;
    int32_t current_error = -1;
    int32_t current_error_target = -1;
    int32_t current_popped = -1;
    int32_t current_exit_op = -1;
    /* Leaving in NOPs slows down the interpreter and messes up the stats */
    _PyUOpInstruction *copy_to = &buffer[0];
    for (int i = 0; i < length; i++) {
        _PyUOpInstruction *inst = &buffer[i];
        if (inst->opcode != _NOP) {
            if (copy_to != inst) {
                *copy_to = *inst;
            }
            copy_to++;
        }
    }
    length = (int)(copy_to - buffer);
    int next_spare = length;
    for (int i = 0; i < length; i++) {
        _PyUOpInstruction *inst = &buffer[i];
        int base_opcode = _PyUop_Uncached[inst->opcode];
        assert(inst->opcode != _NOP);
        int32_t target = inst->format == UOP_FORMAT_TARGET ? (int32_t)uop_get_target(inst) : -1;
        int32_t error_target = target;
        if ((_PyUop_Flags[base_opcode] & HAS_ERROR_FLAG) &&
            inst->format == UOP_FORMAT_JUMP)
        {
            error_target = inst->error_target;
        }
        uint16_t exit_flags = _PyUop_Flags[base_opcode] & (HAS_EXIT_FLAG | HAS_DEOPT_FLAG | HAS_PERIODIC_FLAG);
        // A translated bytecode branch already has an in-executor target.
        // Other exits still leave the method.
        if (exit_flags && inst->format != UOP_FORMAT_JUMP) {
            uint16_t base_exit_op = _EXIT;
            if (exit_flags & HAS_DEOPT_FLAG) {
                base_exit_op = _DEOPT;
            }
            else if (exit_flags & HAS_PERIODIC_FLAG) {
                base_exit_op = _HANDLE_PENDING_AND_DEOPT;
            }
            int32_t jump_target = target;
            int exit_depth = get_cached_entries_for_side_exit(inst);
            assert(_PyUop_Caching[base_exit_op].entries[exit_depth].opcode > 0);
            int16_t exit_op = _PyUop_Caching[base_exit_op].entries[exit_depth].opcode;
            if (jump_target != current_jump_target || current_exit_op != exit_op) {
                if (next_spare >= capacity || next_spare > UINT16_MAX) {
                    return 0;
                }
                make_exit(&buffer[next_spare], exit_op, jump_target);
                current_exit_op = exit_op;
                current_jump_target = jump_target;
                current_jump = next_spare;
                next_spare++;
            }
            buffer[i].jump_target = current_jump;
            buffer[i].format = UOP_FORMAT_JUMP;
        }
        if (_PyUop_Flags[base_opcode] & HAS_ERROR_FLAG) {
            int popped = (_PyUop_Flags[base_opcode] & HAS_ERROR_NO_POP_FLAG) ? 0 :
                         _PyUop_num_popped(base_opcode, inst->oparg);
            assert(error_target >= 0);
            if (error_target != current_error_target || popped != current_popped) {
                if (next_spare >= capacity || next_spare > UINT16_MAX) {
                    return 0;
                }
                current_popped = popped;
                current_error = next_spare;
                current_error_target = error_target;
                make_exit(&buffer[next_spare], _ERROR_POP_N_r00, 0);
                buffer[next_spare].operand0 = error_target;
                next_spare++;
            }
            buffer[i].error_target = current_error;
            if (buffer[i].format == UOP_FORMAT_TARGET) {
                buffer[i].format = UOP_FORMAT_JUMP;
                buffer[i].jump_target = 0;
            }
        }
    }
    return next_spare;
}

static _PyExecutorObject *
allocate_executor(int length)
{
    assert(length > 0);
    Py_ssize_t uops_size = (Py_ssize_t)length * sizeof(_PyUOpInstruction);
    _PyExecutorObject *executor = PyObject_NewVar(_PyExecutorObject, &_PyUOpExecutor_Type, uops_size);
    if (executor == NULL) {
        return NULL;
    }
    executor->code_weakref = NULL;
    executor->bloom_array_idx = -1;
    _PyExecutor_SetValid(executor, false);
    executor->code_size = (uint32_t)length;
    executor->jit_size = 0;
    executor->jit_code = NULL;
    executor->jit_registration = NULL;
    return executor;
}

#ifdef Py_DEBUG

#define CHECK(PRED) \
if (!(PRED)) { \
    printf(#PRED " at %d\n", i); \
    assert(0); \
}

static int
target_unused(int opcode)
{
    return (_PyUop_Flags[opcode] & (HAS_ERROR_FLAG | HAS_EXIT_FLAG | HAS_DEOPT_FLAG)) == 0;
}

static void
sanity_check(_PyExecutorObject *executor)
{
    uint32_t i = 0;
    CHECK(_PyUop_Uncached[executor->uops[0].opcode] == _START_EXECUTOR);
    for (; i < executor->code_size; i++) {
        const _PyUOpInstruction *inst = &executor->uops[i];
        uint16_t opcode = inst->opcode;
        uint16_t base_opcode = _PyUop_Uncached[opcode];
        CHECK(opcode > MAX_UOP_ID);
        CHECK(opcode <= MAX_UOP_REGS_ID);
        CHECK(base_opcode <= MAX_UOP_ID);
        CHECK(base_opcode != 0);
        switch(inst->format) {
            case UOP_FORMAT_TARGET:
                CHECK(target_unused(base_opcode));
                break;
            case UOP_FORMAT_JUMP:
                CHECK(inst->jump_target < executor->code_size);
                break;
        }
        if (_PyUop_Flags[base_opcode] & HAS_ERROR_FLAG) {
            CHECK(inst->format == UOP_FORMAT_JUMP);
            CHECK(inst->error_target < executor->code_size);
        }
    }
}

#undef CHECK
#endif

// Compile `buffer`, then make the complete executor visible to invalidation.
static _PyExecutorObject *
make_executor_from_uops(_PyUOpInstruction *buffer, int length, const _PyBloomFilter *dependencies, PyCodeObject *code)
{
    _PyExecutorObject *executor = allocate_executor(length);
    if (executor == NULL) {
        return NULL;
    }

    assert(_PyUop_Uncached[buffer[0].opcode] == _START_EXECUTOR);
    memcpy(executor->uops, buffer, (size_t)length * sizeof(_PyUOpInstruction));
    executor->uops[0].operand0 = (uint64_t)executor;
    for (int i = 0; i < length; i++) {
        if (_PyUop_Uncached[executor->uops[i].opcode] == _EXIT) {
            executor->uops[i].operand0 = executor->uops[i].target;
        }
    }
#ifdef Py_DEBUG
    char *python_lltrace = Py_GETENV("PYTHON_LLTRACE");
    int lltrace = 0;
    if (python_lltrace != NULL && *python_lltrace >= '0') {
        lltrace = *python_lltrace - '0';  // TODO: Parse an int and all that
    }
    if (lltrace >= 2) {
        printf("Optimized uops (length %d):\n", length);
        for (int i = 0; i < length; i++) {
            printf("%4d OPTIMIZED: ", i);
            _PyUOpPrint(&executor->uops[i]);
            printf("\n");
        }
    }
    sanity_check(executor);
#endif
#ifdef _Py_JIT
    if (_PyJIT_Compile(executor, executor->uops, length)) {
        Py_DECREF(executor);
        return NULL;
    }
#endif
    executor->code_weakref = PyWeakref_NewRef((PyObject *)code, NULL);
    if (executor->code_weakref == NULL || link_executor(executor, dependencies) < 0) {
        Py_DECREF(executor);
        return NULL;
    }
    return executor;
}

#ifdef Py_STATS
// Return the number of non-NOP uops.
int effective_uop_count(_PyUOpInstruction *buffer, int length)
{
    int nop_count = 0;
    for (int i = 0; i < length; i++) {
        int opcode = buffer[i].opcode;
        if (opcode == _NOP) {
            nop_count++;
        }
    }
    return length - nop_count;
}
#endif


typedef struct {
    _PyUOpInstruction *instruction;
    uint16_t target;
    uint8_t depth;
} UOpJumpEdge;

static bool
cache_depth_merge(int8_t *depth, int incoming)
{
    assert(incoming >= 0 && incoming <= MAX_CACHED_REGISTER);
    // Keep the shallowest incoming cache. Deeper edges spill in the
    // trampolines emitted after allocation.
    if (*depth < 0 || incoming < *depth) {
        *depth = (int8_t)incoming;
        return true;
    }
    return false;
}

static int
cache_edge_depth(int uop, const _PyUopTOSentry *entry)
{
    if (uop == _JUMP) {
        return entry->output;
    }
    assert(_PyUop_Flags[uop] & HAS_EXIT_FLAG);
    return entry->exit;
}

static int
remove_redundant_bookkeeping(_PyUOpInstruction *buffer, int length)
{
    uint16_t *index_map = PyMem_Malloc((size_t)(length + 1) * sizeof(*index_map));
    uint8_t *block_starts = PyMem_Malloc((size_t)length);
    if (index_map == NULL || block_starts == NULL) {
        PyMem_Free(index_map);
        PyMem_Free(block_starts);
        PyErr_NoMemory();
        return -1;
    }
    uop_find_block_starts(buffer, length, block_starts);

    int write = 0;
    bool pending_set_ip = false;
    bool may_have_escaped = true;
    _PyUOpInstruction set_ip;
    for (int i = 0; i < length; i++) {
        if (block_starts[i]) {
            pending_set_ip = false;
            may_have_escaped = true;
        }
        assert(write <= UINT16_MAX);
        index_map[i] = (uint16_t)write;
        int opcode = buffer[i].opcode;
        if (opcode == _SET_IP) {
            set_ip = buffer[i];
            pending_set_ip = true;
            continue;
        }
        if (opcode == _CHECK_VALIDITY) {
            if (!may_have_escaped) {
                continue;
            }
            may_have_escaped = false;
        }
        else if ((_PyUop_Flags[opcode] & HAS_ESCAPES_FLAG) ||
                 opcode == _PUSH_FRAME)
        {
            if (pending_set_ip) {
                buffer[write++] = set_ip;
                pending_set_ip = false;
            }
            may_have_escaped = true;
        }
        buffer[write++] = buffer[i];
        if (opcode == _START_EXECUTOR) {
            may_have_escaped = false;
        }
    }
    assert(write <= UINT16_MAX);
    index_map[length] = (uint16_t)write;
    for (int i = 0; i < write; i++) {
        if (buffer[i].format == UOP_FORMAT_JUMP) {
            buffer[i].jump_target = index_map[buffer[i].jump_target];
        }
    }

    PyMem_Free(index_map);
    PyMem_Free(block_starts);
    return write;
}

static int
remove_redundant_jumps(_PyUOpInstruction *buffer, int length)
{
    uint16_t *index_map = PyMem_Malloc((size_t)(length + 1) * sizeof(*index_map));
    if (index_map == NULL) {
        PyErr_NoMemory();
        return -1;
    }

    int write = 0;
    for (int i = 0; i < length; i++) {
        assert(write <= UINT16_MAX);
        index_map[i] = (uint16_t)write;
        if (_PyUop_Uncached[buffer[i].opcode] == _JUMP &&
            buffer[i].format == UOP_FORMAT_JUMP &&
            buffer[i].jump_target == i + 1)
        {
            continue;
        }
        buffer[write++] = buffer[i];
    }
    assert(write <= UINT16_MAX);
    index_map[length] = (uint16_t)write;
    for (int i = 0; i < write; i++) {
        if (buffer[i].format == UOP_FORMAT_JUMP) {
            assert(buffer[i].jump_target < length);
            buffer[i].jump_target = index_map[buffer[i].jump_target];
        }
    }

    PyMem_Free(index_map);
    return write;
}

static void
analyze_cache_depths(const _PyUOpInstruction *buffer, int length, const uint8_t *block_starts, int8_t *entry_depths)
{
    memset(entry_depths, -1, (size_t)length);
    entry_depths[0] = 0;
    bool changed;
    do {
        changed = false;
        for (int start = 0; start < length; start++) {
            if (!block_starts[start] || entry_depths[start] < 0) {
                continue;
            }
            int depth = entry_depths[start];
            for (int i = start; i < length && (i == start || !block_starts[i]); i++) {
                int uop = buffer[i].opcode;
                if (uop == _NOP) {
                    continue;
                }
                int input = _PyUop_Caching[uop].best[depth];
                const _PyUopTOSentry *entry = &_PyUop_Caching[uop].entries[input];
                assert(entry->opcode > 0);
                if (buffer[i].format == UOP_FORMAT_JUMP) {
                    int target = buffer[i].jump_target;
                    changed |= cache_depth_merge(&entry_depths[target], cache_edge_depth(uop, entry));
                }
                depth = entry->output;
            }
        }
    } while (changed);
    for (int i = 0; i < length; i++) {
        if (block_starts[i] && entry_depths[i] < 0) {
            entry_depths[i] = 0;
        }
    }
}

static bool
emit_cache_adjustment(_PyUOpInstruction **write, _PyUOpInstruction *limit, int from_depth, int to_depth)
{
    if (from_depth == to_depth) {
        return true;
    }
    if (*write >= limit) {
        return false;
    }
    **write = (_PyUOpInstruction){
        .opcode = _PyUop_SpillsAndReloads[from_depth][to_depth],
        .format = UOP_FORMAT_TARGET,
    };
    assert((*write)->opcode != 0);
    (*write)++;
    return true;
}

static int
stack_allocate(_PyUOpInstruction *buffer, _PyUOpInstruction *output, int length)
{
    assert(buffer[0].opcode == _START_EXECUTOR);
    // Input and output share one allocation. Stop before output overwrites the
    // input that remains to be read.
    assert(output < buffer);
    _PyUOpInstruction *limit = buffer;
    uint16_t *index_map = PyMem_Malloc((size_t)(length + 1) * sizeof(*index_map));
    UOpJumpEdge *edges = PyMem_Malloc((size_t)length * sizeof(*edges));
    uint8_t *block_starts = PyMem_Malloc((size_t)length);
    int8_t *entry_depths = PyMem_Malloc((size_t)length);
    int result = -1;
    if (index_map == NULL || edges == NULL || block_starts == NULL || entry_depths == NULL) {
        PyErr_NoMemory();
        goto done;
    }
    uop_find_block_starts(buffer, length, block_starts);
    analyze_cache_depths(buffer, length, block_starts, entry_depths);

    int edge_count = 0;
    int depth = 0;
    _PyUOpInstruction *write = output;
    for (int i = 0; i < length; i++) {
        if (block_starts[i]) {
            depth = entry_depths[i];
        }
        if (write - output > UINT16_MAX) {
            goto too_large;
        }
        index_map[i] = (uint16_t)(write - output);
        int uop = buffer[i].opcode;
        if (uop == _NOP) {
            continue;
        }
        int input = _PyUop_Caching[uop].best[depth];
        if (!emit_cache_adjustment(&write, limit, depth, input) || write >= limit) {
            goto too_large;
        }
        depth = input;
        *write = buffer[i];
        const _PyUopTOSentry *entry = &_PyUop_Caching[uop].entries[depth];
        assert(entry->opcode > 0);
        write->opcode = entry->opcode;
        if (write->format == UOP_FORMAT_JUMP) {
            assert(edge_count < length);
            edges[edge_count++] = (UOpJumpEdge){
                .instruction = write,
                .target = write->jump_target,
                .depth = (uint8_t)cache_edge_depth(uop, entry),
            };
        }
        write++;
        depth = entry->output;
    }
    if (write - output > UINT16_MAX) {
        goto too_large;
    }
    index_map[length] = (uint16_t)(write - output);

    // Only disagreeing edges need a tiny spill-and-jump trampoline.
    for (int i = 0; i < edge_count; i++) {
        UOpJumpEdge *edge = &edges[i];
        assert(block_starts[edge->target]);
        int target_depth = entry_depths[edge->target];
        uint16_t target = index_map[edge->target];
        if (edge->depth == target_depth) {
            edge->instruction->jump_target = target;
            continue;
        }
        if (write - output > UINT16_MAX) {
            goto too_large;
        }
        edge->instruction->jump_target = (uint16_t)(write - output);
        if (!emit_cache_adjustment(&write, limit, edge->depth, target_depth) || write >= limit) {
            goto too_large;
        }
        const _PyUopTOSentry *jump = &_PyUop_Caching[_JUMP].entries[target_depth];
        assert(jump->opcode > 0);
        *write++ = (_PyUOpInstruction){
            .opcode = jump->opcode,
            .format = UOP_FORMAT_JUMP,
            .jump_target = target,
        };
    }

    result = (int)(write - output);
    goto done;

too_large:
    result = 0;

done:
    PyMem_Free(index_map);
    PyMem_Free(edges);
    PyMem_Free(block_starts);
    PyMem_Free(entry_depths);
    return result;
}

static int
uop_optimize(_PyInterpreterFrame *frame, _Py_CODEUNIT *bytecode, _PyExecutorObject **executor_ptr)
{
    OPT_STAT_INC(attempts);
    _PyBloomFilter dependencies;
    _Py_BloomFilter_Init(&dependencies);
    PyCodeObject *code = _PyFrame_GetCode(frame);
    assert(bytecode == _PyFrame_GetBytecode(frame));
    int buffer_size = estimate_uop_buffer_length(code, bytecode);
    if (buffer_size <= 0) {
        return buffer_size;
    }
#ifndef Py_GIL_DISABLED
    buffer_size = Py_MAX(buffer_size, MIN_INLINE_BUFFER_SIZE);
#endif
    _PyUOpInstruction *storage = PyMem_Malloc((size_t)buffer_size * 3 * sizeof(_PyUOpInstruction));
    if (storage == NULL) {
        PyErr_NoMemory();
        return -1;
    }
    int result = -1;
    _PyUOpInstruction *buffer = storage + buffer_size * 2;
    int length = translate_bytecode_to_uops(code, bytecode, buffer, buffer_size, &dependencies);
    if (length <= 0) {
        result = length;
        goto done;
    }
    OPT_STAT_INC(traces_created);
    assert(length >= 1);

#ifndef Py_GIL_DISABLED
    if (_PyInterpreterState_GET()->opt_config.uops_optimize_enabled) {
        _PyUOpInstruction *first = storage + buffer_size;
        _PyUOpInstruction *second = storage + buffer_size * 2;
        int inline_budget = MAX_INLINE_BUDGET - (int)Py_SIZE(code);
        for (;;) {
            _PyUOpInstruction *optimized = buffer == first ? second : first;
            PyFunctionObject *function = _PyFrame_GetFunction(frame);
            length = _Py_uop_analyze_and_optimize(function, buffer, length,
                                                  optimized, buffer_size, &dependencies);
            if (length <= 0) {
                result = length;
                goto done;
            }
            buffer = optimized;
            _PyUOpInstruction *expanded = buffer == first ? second : first;
            bool did_inline;
            int expanded_length = inline_method_calls(buffer, length, expanded, buffer_size,
                                                      &inline_budget, &dependencies, &did_inline);
            if (expanded_length <= 0) {
                result = expanded_length;
                goto done;
            }
            buffer = expanded;
            length = expanded_length;
            if (!did_inline) {
                break;
            }
        }
    }
#endif

    /* Fix up */
    for (int pc = 0; pc < length; pc++) {
        int opcode = buffer[pc].opcode;
        int oparg = buffer[pc].oparg;
        if (opcode == _GUARD_IS_TRUE_POP || opcode == _GUARD_IS_FALSE_POP) {
            // Lower only after inlining, so analysis can still fold branches.
#ifdef Py_STACKREF_DEBUG
            uintptr_t true_bits = _Py_STACKREF_TRUE_INDEX;
            uintptr_t false_bits = _Py_STACKREF_FALSE_INDEX;
#else
            uintptr_t true_bits = (uintptr_t)&_Py_TrueStruct;
            uintptr_t false_bits = (uintptr_t)&_Py_FalseStruct;
#endif
            for (int bit = 4; bit < 8; bit++) {
                uintptr_t mask = (uintptr_t)1 << bit;
                if ((true_bits ^ false_bits) & mask) {
                    bool test_set = (true_bits & mask) != 0;
                    test_set ^= opcode == _GUARD_IS_FALSE_POP;
                    buffer[pc].opcode = opcode = test_set ? _GUARD_BIT_IS_SET_POP : _GUARD_BIT_IS_UNSET_POP;
                    buffer[pc].oparg = oparg = bit;
                    break;
                }
            }
        }
        ReplicationRange replication = _PyUop_Replication[opcode];
        if (oparg >= replication.start && oparg < replication.stop) {
            buffer[pc].opcode = opcode + oparg + 1 - replication.start;
            size_t name_length = strlen(_PyOpcode_uop_name[opcode]);
            assert(strncmp(_PyOpcode_uop_name[buffer[pc].opcode], _PyOpcode_uop_name[opcode], name_length) == 0);
        }
        assert(_PyOpcode_uop_name[buffer[pc].opcode]);
    }

    length = remove_redundant_bookkeeping(buffer, length);
    if (length <= 0) {
        result = length;
        goto done;
    }

    OPT_HIST(effective_uop_count(buffer, length), optimized_trace_length_hist);
    _PyUOpInstruction *output = storage;
    length = stack_allocate(buffer, output, length);
    if (length <= 0) {
        result = length;
        goto done;
    }
    buffer = output;
    length = remove_redundant_jumps(buffer, length);
    if (length <= 0) {
        result = length;
        goto done;
    }
    length = prepare_for_execution(buffer, length, buffer_size * 2);
    if (length <= 0) {
        result = length;
        goto done;
    }
    _PyExecutorObject *executor = make_executor_from_uops(buffer, length, &dependencies, code);
    if (executor == NULL) {
        if (PyErr_ExceptionMatches(PyExc_RuntimeWarning)) {
            PyErr_Clear();
            result = 0;
        }
        goto done;
    }

    *executor_ptr = executor;
    result = 1;

done:
    PyMem_Free(storage);
    return result;
}


/*****************************************
 *        Executor management
 ****************************************/

static int
link_executor(_PyExecutorObject *executor, const _PyBloomFilter *bloom)
{
    assert(!_PyExecutor_IsValid(executor));
    assert(executor->code_weakref != NULL);
    assert(executor->bloom_array_idx == -1);
    PyInterpreterState *interp = _PyInterpreterState_GET();
    FT_MUTEX_LOCK(&interp->executor_mutex);
    if (interp->executor_count == interp->executor_capacity) {
        size_t new_cap = interp->executor_capacity ? interp->executor_capacity * 2 : 64;
        _PyBloomFilter *new_blooms = PyMem_Realloc(interp->executor_blooms, new_cap * sizeof(_PyBloomFilter));
        if (new_blooms == NULL) {
            FT_MUTEX_UNLOCK(&interp->executor_mutex);
            PyErr_NoMemory();
            return -1;
        }
        _PyExecutorObject **new_ptrs = PyMem_Realloc(interp->executor_ptrs, new_cap * sizeof(_PyExecutorObject *));
        if (new_ptrs == NULL) {
            // PyMem_Realloc may have freed the old bloom array, so preserve the
            // new pointer even though the logical capacity does not change.
            interp->executor_blooms = new_blooms;
            FT_MUTEX_UNLOCK(&interp->executor_mutex);
            PyErr_NoMemory();
            return -1;
        }
        interp->executor_blooms = new_blooms;
        interp->executor_ptrs = new_ptrs;
        interp->executor_capacity = new_cap;
    }
    size_t idx = interp->executor_count++;
    interp->executor_blooms[idx] = *bloom;
    interp->executor_ptrs[idx] = executor;
    Py_INCREF(executor);
    executor->bloom_array_idx = (int32_t)idx;
    _PyExecutor_SetValid(executor, true);
    FT_MUTEX_UNLOCK(&interp->executor_mutex);
    return 0;
}

static void
unlink_executor_lock_held(PyInterpreterState *interp, _PyExecutorObject *executor)
{
    int32_t idx = executor->bloom_array_idx;
    assert(idx >= 0 && (size_t)idx < interp->executor_count);
    size_t last = --interp->executor_count;
    if ((size_t)idx != last) {
        // Swap-remove the last element into the vacated slot.
        interp->executor_blooms[idx] = interp->executor_blooms[last];
        interp->executor_ptrs[idx] = interp->executor_ptrs[last];
        interp->executor_ptrs[idx]->bloom_array_idx = idx;
    }
    executor->bloom_array_idx = -1;
}

// Return a strong reference to the code this executor was compiled for, if it
// is still alive.
static PyCodeObject *
executor_get_code(_PyExecutorObject *executor)
{
    if (executor->code_weakref == NULL) {
        return NULL;
    }
    PyObject *code = NULL;
    int status = PyWeakref_GetRef(executor->code_weakref, &code);
    assert(status >= 0);
    if (status < 0) {
        PyErr_Clear();
        return NULL;
    }
    assert(code == NULL || PyCode_Check(code));
    return (PyCodeObject *)code;
}

// Detach the executor from the code object that owns it, if any.
static void
executor_detach(_PyExecutorObject *executor, bool was_valid)
{
    PyCodeObject *code = executor_get_code(executor);
    if (code == NULL) {
        return;
    }
    bool detached = false;
    Py_BEGIN_CRITICAL_SECTION(code);
    _PyExecutorObject *current = _PyCode_GetExecutor(code);
    if (current == executor) {
        _PyCode_SetExecutor(code, NULL);
        _PyCode_ResetJITCounter(code);
        detached = true;
    }
    else if (was_valid && current == NULL && _PyCode_GetJITCounter(code) == _Py_JIT_COUNTER_COMPILING) {
        // Invalidation won the race before this executor was published.
        _PyCode_ResetJITCounter(code);
    }
    Py_END_CRITICAL_SECTION();
    if (detached) {
        Py_DECREF(executor);
    }
#ifdef Py_GIL_DISABLED
    if (_PyInterpreterState_GET()->stoptheworld.world_stopped) {
        // PyWeakref_GetRef succeeded while another strong reference kept the
        // code alive. With the world stopped, that reference cannot disappear.
        Py_ssize_t refcount = _Py_ExplicitMergeRefcount((PyObject *)code, -1);
        assert(refcount > 0);
        (void)refcount;
        return;
    }
#endif
    _PyObject_XDecRefDelayed((PyObject *)code);
}

// Invalidation may run while the world is stopped, so it must not run arbitrary
// code. The callback-free weakref and internal destructor make decrefs safe.
static void
executor_invalidate(_PyExecutorObject *executor)
{
    Py_INCREF(executor);
    PyInterpreterState *interp = PyInterpreterState_Get();
    FT_MUTEX_LOCK(&interp->executor_mutex);
    bool was_valid = _PyExecutor_IsValid(executor);
    if (was_valid) {
        _PyExecutor_SetValid(executor, false);
        unlink_executor_lock_held(interp, executor);
    }
    FT_MUTEX_UNLOCK(&interp->executor_mutex);
    executor_detach(executor, was_valid);
    if (was_valid) {
        Py_DECREF(executor);  // Registry reference.
    }
    Py_DECREF(executor);  // Temporary reference.
}

void
_Py_ExecutorInvalidate(_PyExecutorObject *executor)
{
    executor_invalidate(executor);
}

void
_Py_Executor_DependsOn(_PyExecutorObject *executor, void *obj)
{
    PyInterpreterState *interp = _PyInterpreterState_GET();
    FT_MUTEX_LOCK(&interp->executor_mutex);
    if (!_PyExecutor_IsValid(executor)) {
        FT_MUTEX_UNLOCK(&interp->executor_mutex);
        return;
    }
    int32_t idx = executor->bloom_array_idx;
    assert(idx >= 0 && (size_t)idx < interp->executor_count);
    _Py_BloomFilter_Add(&interp->executor_blooms[idx], obj);
    FT_MUTEX_UNLOCK(&interp->executor_mutex);
}

/* Invalidate all executors that depend on `obj`
 * May cause other executors to be invalidated as well.
 * Uses contiguous bloom filter array for cache-friendly scanning.
 */
void
_Py_Executors_InvalidateDependency(PyInterpreterState *interp, void *obj, int is_invalidation)
{
    _PyBloomFilter obj_filter;
    _Py_BloomFilter_Init(&obj_filter);
    _Py_BloomFilter_Add(&obj_filter, obj);
    /* Scan contiguous bloom filter array */
    PyObject *invalidate = PyList_New(0);
    if (invalidate == NULL) {
        goto error;
    }
    /* Clearing an executor can clear others, so we need to make a list of
     * executors to invalidate first */
    FT_MUTEX_LOCK(&interp->executor_mutex);
    for (size_t i = 0; i < interp->executor_count; i++) {
        assert(_PyExecutor_IsValid(interp->executor_ptrs[i]));
        if (bloom_filter_may_contain(&interp->executor_blooms[i], &obj_filter) &&
            PyList_Append(invalidate, (PyObject *)interp->executor_ptrs[i]))
        {
            FT_MUTEX_UNLOCK(&interp->executor_mutex);
            goto error;
        }
    }
    FT_MUTEX_UNLOCK(&interp->executor_mutex);
    for (Py_ssize_t i = 0; i < PyList_GET_SIZE(invalidate); i++) {
        _PyExecutorObject *executor = (_PyExecutorObject *)PyList_GET_ITEM(invalidate, i);
        executor_invalidate(executor);
        if (is_invalidation) {
            OPT_STAT_INC(executors_invalidated);
        }
    }
    Py_DECREF(invalidate);
    return;
error:
    PyErr_Clear();
    Py_XDECREF(invalidate);
    // If we're truly out of memory, wiping out everything is a fine fallback:
    _Py_Executors_InvalidateAll(interp, is_invalidation);
}

/* Invalidate all executors */
void
_Py_Executors_InvalidateAll(PyInterpreterState *interp, int is_invalidation)
{
    for (;;) {
        FT_MUTEX_LOCK(&interp->executor_mutex);
        if (interp->executor_count == 0) {
            FT_MUTEX_UNLOCK(&interp->executor_mutex);
            return;
        }
        _PyExecutorObject *executor = interp->executor_ptrs[interp->executor_count - 1];
        Py_INCREF(executor);
        FT_MUTEX_UNLOCK(&interp->executor_mutex);
        executor_invalidate(executor);
        Py_DECREF(executor);
        if (is_invalidation) {
            OPT_STAT_INC(executors_invalidated);
        }
    }
}

static int
escape_angles(const char *input, Py_ssize_t size, char *buffer) {
    int written = 0;
    for (Py_ssize_t i = 0; i < size; i++) {
        char c = input[i];
        if (c == '<' || c == '>') {
            buffer[written++] = '&';
            buffer[written++] = c == '>' ? 'g' : 'l';
            buffer[written++] = 't';
            buffer[written++] = ';';
        }
        else {
            buffer[written++] = c;
        }
    }
    return written;
}

static void
write_str(PyObject *str, FILE *out)
{
    // Encode the Unicode object to the specified encoding
    PyObject *encoded_obj = PyUnicode_AsEncodedString(str, "utf8", "strict");
    if (encoded_obj == NULL) {
        PyErr_Clear();
        return;
    }
    const char *encoded_str = PyBytes_AsString(encoded_obj);
    Py_ssize_t encoded_size = PyBytes_Size(encoded_obj);
    char buffer[120];
    bool truncated = false;
    if (encoded_size > 24) {
        encoded_size = 24;
        truncated = true;
    }
    int size = escape_angles(encoded_str, encoded_size, buffer);
    fwrite(buffer, 1, size, out);
    if (truncated) {
        fwrite("...", 1, 3, out);
    }
    Py_DECREF(encoded_obj);
}

static int
find_line_number(PyCodeObject *code, _PyExecutorObject *executor)
{
    if (_PyCode_GetExecutor(code) == executor) {
        return PyCode_Addr2Line(code, 0);
    }
    return -1;
}

#define RED "#ff0000"
#define WHITE "#ffffff"
#define BLACK "#000000"

#ifdef Py_STATS

static const char *COLORS[10] = {
    "9",
    "8",
    "7",
    "6",
    "5",
    "4",
    "3",
    "2",
    "1",
    WHITE,
};
const char *
get_background_color(_PyUOpInstruction const *inst, uint64_t max_hotness)
{
    uint64_t hotness = inst->execution_count;
    int index = (hotness * 10)/max_hotness;
    if (index > 9) {
        index = 9;
    }
    if (index < 0) {
        index = 0;
    }
    return COLORS[index];
}

const char *
get_foreground_color(_PyUOpInstruction const *inst, uint64_t max_hotness)
{
    if(_PyUop_Uncached[inst->opcode] == _DEOPT) {
        return RED;
    }
    uint64_t hotness = inst->execution_count;
    int index = (hotness * 10)/max_hotness;
    if (index > 3) {
        return BLACK;
    }
    return WHITE;
}
#endif

static void
write_row_for_uop(_PyExecutorObject *executor, uint32_t i, FILE *out)
{
    /* Write row for uop.
        * The `port` is a marker so that outgoing edges can
        * be placed correctly. If a row is marked `port=17`,
        * then the outgoing edge is `{EXEC_NAME}:17 -> {TARGET}`
        * https://graphviz.readthedocs.io/en/stable/manual.html#node-ports-compass
        */
    _PyUOpInstruction const *inst = &executor->uops[i];
    const char *opname = _PyOpcode_uop_name[inst->opcode];
#ifdef Py_STATS
    const char *bg_color = get_background_color(inst, executor->uops[0].execution_count);
    const char *color = get_foreground_color(inst, executor->uops[0].execution_count);
    fprintf(out, "        <tr><td port=\"i%d\" border=\"1\" color=\"%s\" bgcolor=\"%s\" ><font color=\"%s\"> %s&nbsp;--&nbsp; %" PRIu64 "</font></td></tr>\n",
        i, color, bg_color, color, opname, inst->execution_count);
#else
    const char *color = (_PyUop_Uncached[inst->opcode] == _DEOPT) ? RED : BLACK;
    fprintf(out, "        <tr><td port=\"i%d\" border=\"1\" color=\"%s\" >%s op0=%" PRIu64 "</td></tr>\n", i, color, opname, inst->operand0);
#endif
}

// Write one executor as a Graphviz HTML table. With Py_STATS, each row also
// includes its execution count.
static void
executor_to_gv(_PyExecutorObject *executor, FILE *out)
{
    PyCodeObject *code = executor_get_code(executor);
    fprintf(out, "executor_%p [\n", executor);
    fprintf(out, "    shape = none\n");

    // Write the HTML table for the uops.
    fprintf(out, "    label = <<table border=\"0\" cellspacing=\"0\">\n");
    fprintf(out, "        <tr><td port=\"start\" border=\"1\" ><b>Executor</b></td></tr>\n");
    if (code == NULL) {
        fprintf(out, "        <tr><td border=\"1\" >No code object</td></tr>\n");
    }
    else {
        fprintf(out, "        <tr><td  border=\"1\" >");
        write_str(code->co_qualname, out);
        int line = find_line_number(code, executor);
        fprintf(out, ": %d</td></tr>\n", line);
    }
    for (uint32_t i = 0; i < executor->code_size; i++) {
        write_row_for_uop(executor, i, out);
    }
    fprintf(out, "    </table>>\n");
    fprintf(out, "]\n\n");
    Py_XDECREF(code);
}

// Write a stable snapshot of the live executors in Graphviz format.
int
_PyDumpExecutors(FILE *out)
{
    PyInterpreterState *interp = PyInterpreterState_Get();
    FT_MUTEX_LOCK(&interp->executor_mutex);
    size_t count = interp->executor_count;
    _PyExecutorObject **executors = NULL;
    if (count != 0) {
        executors = PyMem_Malloc(count * sizeof(*executors));
        if (executors == NULL) {
            FT_MUTEX_UNLOCK(&interp->executor_mutex);
            PyErr_NoMemory();
            return -1;
        }
        for (size_t i = 0; i < count; i++) {
            executors[i] = (_PyExecutorObject *)Py_NewRef(interp->executor_ptrs[i]);
        }
    }
    FT_MUTEX_UNLOCK(&interp->executor_mutex);

    fprintf(out, "digraph executors {\n\n");
    fprintf(out, "    rankdir = \"LR\"\n\n");
    fprintf(out, "    node [colorscheme=greys9]\n");
    for (size_t i = 0; i < count; i++) {
        executor_to_gv(executors[i], out);
        Py_DECREF(executors[i]);
    }
    fprintf(out, "}\n\n");
    PyMem_Free(executors);
    return 0;
}

#else

int
_PyDumpExecutors(FILE *out)
{
    PyErr_SetString(PyExc_NotImplementedError, "No JIT available");
    return -1;
}

#endif /* _Py_TIER2 */
