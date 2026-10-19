#ifdef _Py_TIER2

/*
 * This file contains the support code for CPython's uops optimizer.
 * It also performs some simple optimizations.
 * It performs a traditional data-flow analysis[1] over the method's uops.
 * Using the information gained, it chooses to emit, or skip certain instructions
 * if possible.
 *
 * [1] For information on data-flow analysis, please see
 * https://clang.llvm.org/docs/DataFlowAnalysisIntro.html
 *
 * */
#include "Python.h"
#include "opcode.h"
#include "pycore_dict.h"
#include "pycore_interp.h"
#include "pycore_opcode_metadata.h"
#include "pycore_opcode_utils.h"
#include "pycore_pystate.h"       // _PyInterpreterState_GET()
#include "pycore_pyatomic_ft_wrappers.h" // FT_ATOMIC_*
#include "pycore_uop_metadata.h"
#include "pycore_long.h"
#include "pycore_interpframe.h"  // _PyFrame_GetCode
#include "pycore_optimizer.h"
#include "pycore_object.h"
#include "pycore_function.h"
#include "pycore_uop_ids.h"
#include "pycore_range.h"
#include "pycore_unicodeobject.h"
#include "pycore_ceval.h"
#include "pycore_floatobject.h"
#include "pycore_setobject.h"
#include "pycore_typeobject.h"

#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>

#ifdef Py_DEBUG
    extern const char *_PyUOpName(int index);
    extern void _PyUOpPrint(const _PyUOpInstruction *uop);
    extern void _PyUOpSymPrint(JitOptRef ref);
    static const char *const DEBUG_ENV = "PYTHON_OPT_DEBUG";
    static inline int get_lltrace(void) {
        char *uop_debug = Py_GETENV(DEBUG_ENV);
        int lltrace = 0;
        if (uop_debug != NULL && *uop_debug >= '0') {
            lltrace = *uop_debug - '0';  // TODO: Parse an int and all that
        }
        return lltrace;
    }
    #define DPRINTF(level, ...) \
    if (get_lltrace() >= (level)) { printf(__VA_ARGS__); }

static void
dump_abstract_stack(_Py_UOpsAbstractFrame *frame, JitOptRef *stack_pointer)
{
    printf("    locals=[");
    for (int i = 0 ; i < frame->locals_len; i++) {
        if (i > 0) {
            printf(", ");
        }
        _PyUOpSymPrint(frame->locals[i]);
    }
    printf("]\n");
    if (stack_pointer < frame->stack) {
        printf("    stack=%d\n", (int)(stack_pointer - frame->stack));
    }
    else {
        printf("    stack=[");
        for (JitOptRef *ptr = frame->stack; ptr < stack_pointer; ptr++) {
            if (ptr != frame->stack) {
                printf(", ");
            }
            _PyUOpSymPrint(*ptr);
        }
        printf("]\n");
    }
    fflush(stdout);
}

static void
dump_uop(JitOptContext *ctx, const char *label, int index,
              const _PyUOpInstruction *instr, JitOptRef *stack_pointer)
{
    if (get_lltrace() >= 3) {
        printf("%4d %s: ", index, label);
        _PyUOpPrint(instr);
        printf("\n");
        if (get_lltrace() >= 5 && ctx->frame->code != ((PyCodeObject *)&_Py_InitCleanup)) {
            dump_abstract_stack(ctx->frame, stack_pointer);
        }
    }
}

static void
dump_uops(JitOptContext *ctx, const char *label,
          _PyUOpInstruction *start, JitOptRef *stack_pointer)
{
    int current_len = uop_buffer_length(&ctx->out_buffer);
    int added_count = (int)(ctx->out_buffer.next - start);
    for (int j = 0; j < added_count; j++) {
        dump_uop(ctx, label, current_len - added_count + j, &start[j], stack_pointer);
    }
}

#define DUMP_UOP dump_uop
#define DUMP_UOPS dump_uops

#else
    #define DPRINTF(level, ...)
    #define DUMP_UOP(ctx, label, index, instr, stack_pointer)
    #define DUMP_UOPS(ctx, label, start, stack_pointer)
#endif

static int
get_mutations(PyObject* dict) {
    assert(PyDict_CheckExact(dict));
    PyDictObject *d = (PyDictObject *)dict;
    uint64_t tag = FT_ATOMIC_LOAD_UINT64_RELAXED(d->_ma_watcher_tag);
    return (tag >> DICT_MAX_WATCHERS) & ((1 << DICT_WATCHED_MUTATION_BITS) - 1);
}

static void
increment_mutations(PyObject* dict) {
    assert(PyDict_CheckExact(dict));
    PyDictObject *d = (PyDictObject *)dict;
    FT_ATOMIC_ADD_UINT64(d->_ma_watcher_tag, 1ULL << DICT_MAX_WATCHERS);
}

/* The first two dict watcher IDs are reserved for CPython,
 * so we don't need to check that they haven't been used */
#define BUILTINS_WATCHER_ID 0
#define GLOBALS_WATCHER_ID  1
#define TYPE_WATCHER_ID  0

static int
globals_watcher_callback(PyDict_WatchEvent event, PyObject* dict,
                         PyObject* key, PyObject* new_value)
{
    RARE_EVENT_STAT_INC(watched_globals_modification);
    assert(get_mutations(dict) < _Py_MAX_ALLOWED_GLOBALS_MODIFICATIONS);
    _Py_Executors_InvalidateDependency(_PyInterpreterState_GET(), dict, 1);
    increment_mutations(dict);
    PyDict_Unwatch(GLOBALS_WATCHER_ID, dict);
    return 0;
}

static int
type_watcher_callback(PyTypeObject* type)
{
    _Py_Executors_InvalidateDependency(_PyInterpreterState_GET(), type, 1);
    PyType_Unwatch(TYPE_WATCHER_ID, (PyObject *)type);
    return 0;
}

static int
_setup_optimizer_watchers(void *Py_UNUSED(arg))
{
    PyInterpreterState *interp = _PyInterpreterState_GET();
    FT_ATOMIC_STORE_PTR_RELEASE(interp->dict_state.watchers[GLOBALS_WATCHER_ID], globals_watcher_callback);
    interp->type_watchers[TYPE_WATCHER_ID] = type_watcher_callback;
    return 0;
}

static void
watch_type(PyTypeObject *type, _PyBloomFilter *filter)
{
    if (_Py_IsImmortal(type) && (type->tp_flags & Py_TPFLAGS_IMMUTABLETYPE)) {
        return;
    }
    PyType_Watch(TYPE_WATCHER_ID, (PyObject *)type);
    _Py_BloomFilter_Add(filter, type);
}

static PyObject *
convert_global_to_const(_PyUOpInstruction *inst, PyObject *obj)
{
    assert(inst->opcode == _LOAD_GLOBAL_MODULE || inst->opcode == _LOAD_GLOBAL_BUILTINS || inst->opcode == _LOAD_ATTR_MODULE);
    assert(PyDict_CheckExact(obj));
    PyDictObject *dict = (PyDictObject *)obj;
    assert(dict->ma_keys->dk_kind == DICT_KEYS_UNICODE);
    PyDictUnicodeEntry *entries = DK_UNICODE_ENTRIES(dict->ma_keys);
    int64_t index = inst->operand1;
    assert(index <= UINT16_MAX);
    if ((int)index >= dict->ma_keys->dk_nentries) {
        return NULL;
    }
    PyDictKeysObject *keys = dict->ma_keys;
    if (keys->dk_version != inst->operand0) {
        return NULL;
    }
    PyObject *res = entries[index].me_value;
    if (res == NULL) {
        return NULL;
    }
    if (_Py_IsImmortal(res)) {
        inst->opcode = _LOAD_CONST_INLINE_BORROW;
    } else {
        inst->opcode = _LOAD_CONST_INLINE;
    }
    inst->operand0 = (uint64_t)res;
    return res;
}

static bool
incorrect_keys(PyObject *obj, uint32_t version)
{
    if (!PyDict_CheckExact(obj)) {
        return true;
    }
    PyDictObject *dict = (PyDictObject *)obj;
    return dict->ma_keys->dk_version != version;
}


#define STACK_LEVEL()     ((int)(stack_pointer - ctx->frame->stack))
#define STACK_SIZE()      ((int)(ctx->frame->stack_len))

#define CURRENT_FRAME_IS_INIT_SHIM() (ctx->frame->code == ((PyCodeObject *)&_Py_InitCleanup))

#define GETLOCAL(idx)          ((ctx->frame->locals[idx]))

#define REPLACE_OP(INST, OP, ARG, OPERAND)    \
    (INST)->opcode = OP;            \
    (INST)->oparg = ARG;            \
    (INST)->operand0 = OPERAND;

#define ADD_OP(OP, ARG, OPERAND) add_op(ctx, this_instr, (OP), (ARG), (OPERAND))

static inline void
add_op(JitOptContext *ctx, _PyUOpInstruction *this_instr,
       uint16_t opcode, uint16_t oparg, uintptr_t operand0)
{
    _PyUOpInstruction *out = ctx->out_buffer.next;
    if (out == ctx->out_buffer.end) {
        ctx->out_of_space = true;
        return;
    }
    assert(out < ctx->out_buffer.end);
    out->opcode = (opcode);
    out->format = this_instr->format;
    out->oparg = (oparg);
    out->target = this_instr->target;
    out->operand0 = (operand0);
    out->operand1 = this_instr->operand1;
    ctx->out_buffer.next++;
}

/* Shortened forms for convenience, used in optimizer_bytecodes.c */
#define sym_is_not_null _Py_uop_sym_is_not_null
#define sym_is_const _Py_uop_sym_is_const
#define sym_is_safe_const _Py_uop_sym_is_safe_const
#define sym_is_not_container _Py_uop_sym_is_not_container
#define sym_get_const _Py_uop_sym_get_const
#define sym_new_const_steal _Py_uop_sym_new_const_steal
#define sym_get_const_as_stackref _Py_uop_sym_get_const_as_stackref
#define sym_new_unknown _Py_uop_sym_new_unknown
#define sym_new_not_null _Py_uop_sym_new_not_null
#define sym_new_type _Py_uop_sym_new_type
#define sym_is_null _Py_uop_sym_is_null
#define sym_new_const _Py_uop_sym_new_const
#define sym_new_null _Py_uop_sym_new_null
#define sym_has_type _Py_uop_sym_has_type
#define sym_get_type _Py_uop_sym_get_type
#define sym_matches_type _Py_uop_sym_matches_type
#define sym_matches_type_version _Py_uop_sym_matches_type_version
#define sym_get_type_version _Py_uop_sym_get_type_version
#define sym_set_null(SYM) _Py_uop_sym_set_null(ctx, SYM)
#define sym_set_non_null(SYM) _Py_uop_sym_set_non_null(ctx, SYM)
#define sym_set_type(SYM, TYPE) _Py_uop_sym_set_type(ctx, SYM, TYPE)
#define sym_set_type_version(SYM, VERSION) _Py_uop_sym_set_type_version(ctx, SYM, VERSION)
#define sym_set_const(SYM, CNST) _Py_uop_sym_set_const(ctx, SYM, CNST)
#define sym_set_compact_int(SYM) _Py_uop_sym_set_compact_int(ctx, SYM)
#define sym_is_bottom _Py_uop_sym_is_bottom
#define sym_truthiness _Py_uop_sym_truthiness
#define frame_new _Py_uop_frame_new
#define frame_new_from_symbol _Py_uop_frame_new_from_symbol
#define frame_pop _Py_uop_frame_pop
#define sym_new_tuple _Py_uop_sym_new_tuple
#define sym_tuple_getitem _Py_uop_sym_tuple_getitem
#define sym_tuple_length _Py_uop_sym_tuple_length
#define sym_is_immortal _Py_uop_symbol_is_immortal
#define sym_is_compact_int _Py_uop_sym_is_compact_int
#define sym_new_compact_int _Py_uop_sym_new_compact_int
#define sym_new_truthiness _Py_uop_sym_new_truthiness
#define sym_new_predicate _Py_uop_sym_new_predicate
#define sym_apply_predicate_narrowing _Py_uop_sym_apply_predicate_narrowing
/* Comparison oparg masks */
#define COMPARE_LT_MASK 2
#define COMPARE_GT_MASK 4
#define COMPARE_EQ_MASK 8

#define JUMP_TO_LABEL(label) goto label;

static int
check_stack_bounds(JitOptContext *ctx, JitOptRef *stack_pointer, int offset, int opcode)
{
    int stack_level = (int)(stack_pointer + (offset) - ctx->frame->stack);
    int should_check = !CURRENT_FRAME_IS_INIT_SHIM() ||
        (opcode == _RETURN_VALUE) ||
        (opcode == _RETURN_GENERATOR) ||
        (opcode == _YIELD_VALUE);
    if (should_check && (stack_level < 0 || stack_level > STACK_SIZE() + MAX_CACHED_REGISTER)) {
        ctx->contradiction = true;
        ctx->done = true;
        return 1;
    }
    return 0;
}

#define CHECK_STACK_BOUNDS(offset) \
    if (check_stack_bounds(ctx, stack_pointer, offset, opcode)) { \
        break; \
    } \

static int
optimize_to_bool(
    _PyUOpInstruction *this_instr,
    JitOptContext *ctx,
    JitOptRef value,
    JitOptRef *result_ptr,
    uint16_t prefix, uint16_t suffix)
{
    if (sym_matches_type(value, &PyBool_Type)) {
        ADD_OP(_NOP, 0, 0);
        *result_ptr = value;
        return 1;
    }
    int truthiness = sym_truthiness(ctx, value);
    if (truthiness >= 0) {
        PyObject *load = truthiness ? Py_True : Py_False;
        if (prefix != _NOP) {
            ADD_OP(prefix, 0, 0);
        }
        ADD_OP(_LOAD_CONST_INLINE_BORROW, 0, (uintptr_t)load);
        if (suffix != _NOP) {
            ADD_OP(suffix, 2, 0);
        }
        *result_ptr = sym_new_const(ctx, load);
        return 1;
    }
    return 0;
}

static void
optimize_dict_known_hash(
    JitOptContext *ctx, _PyBloomFilter *dependencies, _PyUOpInstruction *this_instr,
    PyObject *sub, uint16_t opcode)
{
    if (PyUnicode_CheckExact(sub) || PyLong_CheckExact(sub) || PyBytes_CheckExact(sub)
            || PyFloat_CheckExact(sub) || PyComplex_CheckExact(sub)) {
        // PyObject_Hash can't fail on these types
        ADD_OP(opcode, 0, PyObject_Hash(sub));
    }
    else if (PyTuple_CheckExact(sub)) {
        // only use known hash variant when hash of tuple is already computed
        // since computing it can call arbitrary code
        Py_hash_t hash = ((PyTupleObject *)sub)->ob_hash;
        if (hash != -1) {
            ADD_OP(opcode, 0, hash);
        }
    }
    else if (Py_TYPE(sub)->tp_hash == PyBaseObject_Type.tp_hash) {
        // for user-defined objects which don't override tp_hash
        Py_hash_t hash = PyObject_Hash(sub);
        ADD_OP(opcode, 0, hash);
        watch_type(Py_TYPE(sub), dependencies);
    }
}

static JitOptRef
lookup_attr(JitOptContext *ctx, _PyBloomFilter *dependencies, _PyUOpInstruction *this_instr,
            PyTypeObject *type, PyObject *name,
            uint16_t prefix, uint16_t suffix)
{
    // The cached value may be dead, so we need to do the lookup again... :(
    if (type && PyType_Check(type)) {
        PyObject *lookup = _PyType_Lookup(type, name);
        if (lookup) {
            bool immortal = _Py_IsImmortal(lookup) || (type->tp_flags & Py_TPFLAGS_IMMUTABLETYPE);
            if (prefix != _NOP) {
                ADD_OP(prefix, 0, 0);
            }
            ADD_OP(immortal ? _LOAD_CONST_INLINE_BORROW : _LOAD_CONST_INLINE,
                   0, (uintptr_t)lookup);
            if (suffix != _NOP) {
                ADD_OP(suffix, 2, 0);
            }
            if ((type->tp_flags & Py_TPFLAGS_IMMUTABLETYPE) == 0) {
                watch_type(type, dependencies);
            }
            return sym_new_const(ctx, lookup);
        }
    }
    return sym_new_not_null(ctx);
}

static void
optimize_pop_top(JitOptContext *ctx, _PyUOpInstruction *this_instr, JitOptRef value)
{
    PyTypeObject *typ = sym_get_type(value);
    if (PyJitRef_IsBorrowed(value) ||
        sym_is_immortal(PyJitRef_Unwrap(value)) ||
        sym_is_null(value)) {
        ADD_OP(_POP_TOP_NOP, 0, 0);
    }
    else if (typ == &PyLong_Type) {
        ADD_OP(_POP_TOP_INT, 0, 0);
    }
    else if (typ == &PyFloat_Type) {
        ADD_OP(_POP_TOP_FLOAT, 0, 0);
    }
    else if (typ == &PyUnicode_Type) {
        ADD_OP(_POP_TOP_UNICODE, 0, 0);
    }
    else {
        ADD_OP(_POP_TOP, 0, 0);
    }
}

/* Look up name via super (normal case from supercheck where
   su_obj_type = Py_TYPE(obj)). */
static JitOptRef
lookup_super_attr(JitOptContext *ctx, _PyBloomFilter *dependencies,
                  _PyUOpInstruction *this_instr,
                  PyTypeObject *su_type, PyTypeObject *obj_type,
                  PyObject *name,
                  uint16_t immortal, uint16_t mortal, uint16_t suffix)
{
    if (su_type == NULL || obj_type == NULL) {
        return sym_new_not_null(ctx);
    }
    /* Normal case: obj_type must be a subtype of su_type */
    if (!PyType_IsSubtype(obj_type, su_type)) {
        return sym_new_not_null(ctx);
    }
    PyObject *lookup = _PySuper_LookupDescr(su_type, obj_type, name);
    if (lookup == NULL) {
        if (PyErr_Occurred()) {
            PyErr_Clear();
        }
        return sym_new_not_null(ctx);
    }
    if ((Py_TYPE(lookup)->tp_flags & Py_TPFLAGS_METHOD_DESCRIPTOR) == 0) {
        Py_DECREF(lookup);
        return sym_new_not_null(ctx);
    }
    int opcode = mortal;
    if (_Py_IsImmortal(lookup) || (obj_type->tp_flags & Py_TPFLAGS_IMMUTABLETYPE)) {
        opcode = immortal;
    }
    ADD_OP(_SWAP, 3, 0);
    ADD_OP(_POP_TOP, 0, 0);
    ADD_OP(_POP_TOP, 0, 0);
    ADD_OP(opcode, 0, (uintptr_t)lookup);
    if (suffix != _NOP) {
        ADD_OP(suffix, 2, 0);
    }
    // if obj_type is immutable, then all its superclasses are immutable
    if ((obj_type->tp_flags & Py_TPFLAGS_IMMUTABLETYPE) == 0) {
        watch_type(su_type, dependencies);
        watch_type(obj_type, dependencies);
    }
    return sym_new_const_steal(ctx, lookup);
}

static
PyCodeObject *
get_current_code_object(JitOptContext *ctx)
{
    return (PyCodeObject *)ctx->frame->code;
}

static PyObject *
get_co_name(JitOptContext *ctx, int index)
{
    return PyTuple_GET_ITEM(get_current_code_object(ctx)->co_names, index);
}

#ifdef Py_DEBUG
void
_Py_opt_assert_within_stack_bounds(
    _Py_UOpsAbstractFrame *frame, JitOptRef *stack_pointer,
    const char *filename, int lineno
) {
    if (frame->code == ((PyCodeObject *)&_Py_InitCleanup)) {
        return;
    }
    int level = (int)(stack_pointer - frame->stack);
    if (level < 0) {
        printf("Stack underflow (depth = %d) at %s:%d\n", level, filename, lineno);
        fflush(stdout);
        abort();
    }
    int size = (int)(frame->stack_len) + MAX_CACHED_REGISTER;
    if (level > size) {
        printf("Stack overflow (depth = %d) at %s:%d\n", level, filename, lineno);
        fflush(stdout);
        abort();
    }
}
#endif

#ifdef Py_DEBUG
#define ASSERT_WITHIN_STACK_BOUNDS(F, L) _Py_opt_assert_within_stack_bounds(ctx->frame, stack_pointer, (F), (L))
#else
#define ASSERT_WITHIN_STACK_BOUNDS(F, L) (void)0
#endif

typedef struct {
    PyCodeObject *code;
    PyFunctionObject *func;
    bool globals_watched;
    uint32_t globals_checked_version;
    bool is_c_recursion_checked;
    int stack_height;
    int value_offset;
} UOpFrameState;

typedef struct {
    bool pending;
    bool builtins_watched;
    int frame_count;
    int value_count;
    UOpFrameState *frames;
    JitOptRef *values;
} UOpBlockState;

typedef struct {
    UOpBlockState *states;
    const uint8_t *block_starts;
    int *worklist;
    int length;
    int count;
} MethodAnalysis;

static void
snapshot_clear(JitOptRef ref)
{
    JitOptSymbol *snapshot = PyJitRef_Unwrap(ref);
    if (snapshot->tag == JIT_SYM_KNOWN_VALUE_TAG) {
        Py_CLEAR(snapshot->value.value);
    }
    snapshot->tag = JIT_SYM_UNKNOWN_TAG;
}

static void
snapshot_assign(JitOptRef *dst_ptr, JitOptRef src)
{
    JitOptRef dst = *dst_ptr;
    JitOptSymbol *dst_symbol = PyJitRef_Unwrap(dst);
    JitOptSymbol *src_symbol = PyJitRef_Unwrap(src);
    PyObject *value = src_symbol->tag == JIT_SYM_KNOWN_VALUE_TAG ? src_symbol->value.value : NULL;
    Py_XINCREF(value);
    snapshot_clear(dst);
    memcpy(dst_symbol, src_symbol, sizeof(*dst_symbol));
    dst_ptr->bits = REF_CLEAR_TAG(dst.bits) | REF_GET_TAG(src.bits);
}

static int
snapshot_from_symbol(JitOptRef *snapshot, JitOptRef symbol)
{
    if (PyJitRef_IsNull(symbol) || sym_is_bottom(symbol) ||
        REF_GET_TAG(symbol.bits) == REF_IS_INVALID)
    {
        return 0;
    }
    switch (PyJitRef_Unwrap(symbol)->tag) {
        case JIT_SYM_TUPLE_TAG:
        case JIT_SYM_TRUTHINESS_TAG:
        case JIT_SYM_PREDICATE_TAG: {
            // Arena-local relationships cannot cross blocks, but types can.
            PyTypeObject *type = sym_get_type(symbol);
            snapshot_clear(*snapshot);
            JitOptSymbol *saved = PyJitRef_Unwrap(*snapshot);
            saved->tag = JIT_SYM_KNOWN_CLASS_TAG;
            saved->cls.type = type;
            saved->cls.version = 0;
            snapshot->bits = REF_CLEAR_TAG(snapshot->bits) | REF_GET_TAG(symbol.bits);
            return 1;
        }
        default:
            snapshot_assign(snapshot, symbol);
            return 1;
    }
}

static bool
snapshot_equal(JitOptRef left, JitOptRef right)
{
    if (REF_GET_TAG(left.bits) != REF_GET_TAG(right.bits)) {
        return false;
    }
    JitOptSymbol *a = PyJitRef_Unwrap(left);
    JitOptSymbol *b = PyJitRef_Unwrap(right);
    if (a->tag != b->tag) {
        return false;
    }
    switch (a->tag) {
        case JIT_SYM_UNKNOWN_TAG:
        case JIT_SYM_NULL_TAG:
        case JIT_SYM_NON_NULL_TAG:
        case JIT_SYM_COMPACT_INT:
            return true;
        case JIT_SYM_TYPE_VERSION_TAG:
            return a->version.version == b->version.version;
        case JIT_SYM_KNOWN_CLASS_TAG:
            return a->cls.type == b->cls.type && a->cls.version == b->cls.version;
        case JIT_SYM_KNOWN_VALUE_TAG:
            return a->value.value == b->value.value;
        case JIT_SYM_BOTTOM_TAG:
        case JIT_SYM_TUPLE_TAG:
        case JIT_SYM_TRUTHINESS_TAG:
        case JIT_SYM_PREDICATE_TAG:
            Py_UNREACHABLE();
    }
    Py_UNREACHABLE();
}

static int
snapshot_join(JitOptRef *dst_ptr, JitOptRef src, bool *changed)
{
    uintptr_t dst_tag = REF_GET_TAG(dst_ptr->bits);
    uintptr_t src_tag = REF_GET_TAG(src.bits);
    if (dst_tag == REF_IS_INVALID || src_tag == REF_IS_INVALID) {
        return 0;
    }
    if (dst_tag != src_tag) {
        dst_tag = 0;
        dst_ptr->bits = REF_CLEAR_TAG(dst_ptr->bits);
        src.bits = REF_CLEAR_TAG(src.bits);
        *changed = true;
    }
    if (snapshot_equal(*dst_ptr, src)) {
        return 1;
    }
    PyTypeObject *dst_type = sym_get_type(*dst_ptr);
    PyTypeObject *src_type = sym_get_type(src);
    unsigned int dst_version = sym_get_type_version(*dst_ptr);
    unsigned int src_version = sym_get_type_version(src);
    JitOptSymbol result = { .tag = JIT_SYM_UNKNOWN_TAG };
    JitOptRef result_ref = {
        .bits = (uintptr_t)&result | dst_tag,
    };
    if (sym_is_not_null(*dst_ptr) && sym_is_not_null(src)) {
        if (sym_is_compact_int(*dst_ptr) && sym_is_compact_int(src)) {
            result.tag = JIT_SYM_COMPACT_INT;
        }
        else if (dst_type != NULL && dst_type == src_type) {
            result.tag = JIT_SYM_KNOWN_CLASS_TAG;
            result.cls.type = dst_type;
            result.cls.version = dst_version != 0 && dst_version == src_version ? dst_version : 0;
        }
        else if (dst_version != 0 && dst_version == src_version) {
            result.tag = JIT_SYM_TYPE_VERSION_TAG;
            result.version.version = dst_version;
        }
        else {
            result.tag = JIT_SYM_NON_NULL_TAG;
        }
    }
    if (!snapshot_equal(*dst_ptr, result_ref)) {
        snapshot_assign(dst_ptr, result_ref);
        *changed = true;
    }
    return 1;
}

static int
block_state_allocate(UOpBlockState *state, int frame_count, int value_count)
{
    assert(state->frames == NULL);
    size_t frames_size = (size_t)frame_count * sizeof(UOpFrameState);
    size_t refs_size = (size_t)value_count * sizeof(JitOptRef);
    size_t symbols_size = (size_t)value_count * sizeof(JitOptSymbol);
    // `frames` owns one allocation containing the frame metadata, references,
    // and their backing symbols, in that order.
    state->frames = PyMem_Calloc(1, frames_size + refs_size + symbols_size);
    if (state->frames == NULL) {
        PyErr_NoMemory();
        return -1;
    }
    state->values = (JitOptRef *)((char *)state->frames + frames_size);
    JitOptSymbol *symbols = (JitOptSymbol *)((char *)state->values + refs_size);
    for (int i = 0; i < value_count; i++) {
        symbols[i].tag = JIT_SYM_UNKNOWN_TAG;
        state->values[i] = PyJitRef_Wrap(&symbols[i]);
    }
    return 1;
}

// Return 1 after merging, 0 if the incoming state cannot be represented at
// this block, or -1 on allocation failure.
static int
block_state_merge(UOpBlockState *state, JitOptContext *ctx, bool *changed)
{
    int value_count = 0;
    for (int depth = 0; depth < ctx->curr_frame_depth; depth++) {
        _Py_UOpsAbstractFrame *frame = &ctx->frames[depth];
        int stack_height = (int)(frame->stack_pointer - frame->stack);
        if (stack_height < 0 || stack_height > frame->code->co_stacksize) {
            return 0;
        }
        value_count += frame->code->co_nlocalsplus + stack_height + 1;
    }
    if (state->frames == NULL) {
        int status = block_state_allocate(state, ctx->curr_frame_depth, value_count);
        if (status <= 0) {
            return status;
        }
        state->frame_count = ctx->curr_frame_depth;
        state->value_count = value_count;
        state->builtins_watched = ctx->builtins_watched;
        int value_offset = 0;
        for (int depth = 0; depth < state->frame_count; depth++) {
            _Py_UOpsAbstractFrame *frame = &ctx->frames[depth];
            UOpFrameState *saved = &state->frames[depth];
            int locals_len = frame->code->co_nlocalsplus;
            int stack_height = (int)(frame->stack_pointer - frame->stack);
            *saved = (UOpFrameState){
                .code = frame->code,
                .func = frame->func,
                .globals_watched = frame->globals_watched,
                .globals_checked_version = frame->globals_checked_version,
                .is_c_recursion_checked = frame->is_c_recursion_checked,
                .stack_height = stack_height,
                .value_offset = value_offset,
            };
            int count = locals_len + stack_height + 1;
            for (int i = 0; i < count; i++) {
                JitOptRef symbol;
                if (i < locals_len) {
                    symbol = frame->locals[i];
                }
                else if (i < locals_len + stack_height) {
                    symbol = frame->stack[i - locals_len];
                }
                else {
                    symbol = frame->callable;
                }
                if (!snapshot_from_symbol(&state->values[value_offset + i], symbol)) {
                    return 0;
                }
            }
            value_offset += count;
        }
        *changed = true;
        return 1;
    }
    if (state->frame_count != ctx->curr_frame_depth ||
        state->value_count != value_count)
    {
        return 0;
    }
    bool builtins_watched = state->builtins_watched && ctx->builtins_watched;
    if (state->builtins_watched != builtins_watched) {
        state->builtins_watched = builtins_watched;
        *changed = true;
    }
    for (int depth = 0; depth < state->frame_count; depth++) {
        _Py_UOpsAbstractFrame *frame = &ctx->frames[depth];
        UOpFrameState *saved = &state->frames[depth];
        int stack_height = (int)(frame->stack_pointer - frame->stack);
        if (saved->code != frame->code || saved->func != frame->func ||
            saved->stack_height != stack_height)
        {
            return 0;
        }
        bool globals_watched = saved->globals_watched && frame->globals_watched;
        uint32_t version = saved->globals_checked_version == frame->globals_checked_version ? saved->globals_checked_version : 0;
        bool recursion_checked = saved->is_c_recursion_checked && frame->is_c_recursion_checked;
        if (saved->globals_watched != globals_watched ||
            saved->globals_checked_version != version ||
            saved->is_c_recursion_checked != recursion_checked)
        {
            saved->globals_watched = globals_watched;
            saved->globals_checked_version = version;
            saved->is_c_recursion_checked = recursion_checked;
            *changed = true;
        }
        int locals_len = frame->code->co_nlocalsplus;
        int count = locals_len + stack_height + 1;
        for (int i = 0; i < count; i++) {
            JitOptRef symbol;
            if (i < locals_len) {
                symbol = frame->locals[i];
            }
            else if (i < locals_len + stack_height) {
                symbol = frame->stack[i - locals_len];
            }
            else {
                symbol = frame->callable;
            }
            JitOptSymbol temporary = { .tag = JIT_SYM_UNKNOWN_TAG };
            JitOptRef normalized = PyJitRef_Wrap(&temporary);
            if (!snapshot_from_symbol(&normalized, symbol)) {
                return 0;
            }
            int ok = snapshot_join(&state->values[saved->value_offset + i], normalized, changed);
            snapshot_clear(normalized);
            if (!ok) {
                return 0;
            }
        }
    }
    return 1;
}

static int
block_state_materialize(const UOpBlockState *state, JitOptContext *ctx, _PyBloomFilter *dependencies)
{
    assert(state->frames != NULL);
    assert(state->frame_count > 0);
    _Py_uop_abstractcontext_init(ctx, dependencies);
    for (int depth = 0; depth < state->frame_count; depth++) {
        const UOpFrameState *saved = &state->frames[depth];
        _Py_UOpsAbstractFrame *frame = _Py_uop_frame_new(ctx, saved->code, NULL, 0);
        if (frame == NULL) {
            return 0;
        }
        ctx->curr_frame_depth++;
        int locals_len = saved->code->co_nlocalsplus;
        int count = locals_len + saved->stack_height + 1;
        for (int i = 0; i < count; i++) {
            JitOptRef symbol = sym_new_unknown(ctx);
            if (PyJitRef_IsNull(symbol)) {
                return 0;
            }
            snapshot_assign(&symbol, state->values[saved->value_offset + i]);
            if (i < locals_len) {
                frame->locals[i] = symbol;
            }
            else if (i < locals_len + saved->stack_height) {
                frame->stack[i - locals_len] = symbol;
            }
            else {
                frame->callable = symbol;
            }
        }
        frame->stack_pointer = frame->stack + saved->stack_height;
        frame->func = saved->func;
        frame->globals_watched = saved->globals_watched;
        frame->globals_checked_version = saved->globals_checked_version;
        frame->is_c_recursion_checked = saved->is_c_recursion_checked;
    }
    ctx->frame = &ctx->frames[state->frame_count - 1];
    ctx->builtins_watched = state->builtins_watched;
    return 1;
}

static void
block_states_free(UOpBlockState *states, int length)
{
    if (states == NULL) {
        return;
    }
    for (int i = 0; i < length; i++) {
        if (states[i].frames == NULL) {
            continue;
        }
        for (int j = 0; j < states[i].value_count; j++) {
            snapshot_clear(states[i].values[j]);
        }
        PyMem_Free(states[i].frames);
    }
    PyMem_Free(states);
}

static int
method_block_end(const uint8_t *block_starts, int start, int length)
{
    int end = start + 1;
    while (end < length && !block_starts[end]) {
        end++;
    }
    return end;
}

static void
schedule_block(MethodAnalysis *analysis, int block)
{
    assert(block >= 0 && block < analysis->length);
    assert(analysis->block_starts[block]);
    UOpBlockState *state = &analysis->states[block];
    if (!state->pending) {
        assert(analysis->count < analysis->length);
        state->pending = true;
        analysis->worklist[analysis->count++] = block;
    }
}

static int
take_block(MethodAnalysis *analysis)
{
    assert(analysis->count > 0);
    int block = analysis->worklist[--analysis->count];
    assert(block >= 0 && block < analysis->length);
    assert(analysis->block_starts[block]);
    assert(analysis->states[block].pending);
    analysis->states[block].pending = false;
    return block;
}

static bool
method_terminal(int opcode)
{
    return opcode == _RETURN_VALUE || opcode == _DEOPT || opcode == _EXIT;
}

static PyFunctionObject *
method_inline_candidate(JitOptContext *ctx, JitOptRef callable, uint32_t func_version, bool *from_feedback)
{
    if (from_feedback != NULL) {
        *from_feedback = false;
    }
#ifdef Py_GIL_DISABLED
    return NULL;
#else
    PyObject *obj = sym_get_const(ctx, callable);
    if (obj == NULL) {
        if (!_PyFunction_IsVersionValid(func_version)) {
            return NULL;
        }
        obj = (PyObject *)_PyFunction_LookupByVersion(func_version);
        if (from_feedback != NULL) {
            *from_feedback = obj != NULL;
        }
    }
    if (obj == NULL || !PyFunction_Check(obj)) {
        return NULL;
    }
    PyFunctionObject *func = (PyFunctionObject *)obj;
    if (!_PyFunction_IsVersionValid(func->func_version)) {
        return NULL;
    }
    PyCodeObject *code = (PyCodeObject *)func->func_code;
    for (int depth = 0; depth < ctx->curr_frame_depth; depth++) {
        if (ctx->frames[depth].code == code) {
            return NULL;
        }
    }
    if (ctx->curr_frame_depth >= MAX_ABSTRACT_FRAME_DEPTH ||
        code->co_nlocalsplus > ctx->locals.end - ctx->locals.used ||
        code->co_stacksize > ctx->stack.end - ctx->stack.used)
    {
        return NULL;
    }
    return func;
#endif
}

static int
method_jump_is_taken(JitOptContext *ctx, int opcode, JitOptRef condition)
{
    int truthiness;
    switch (opcode) {
        case _GUARD_IS_TRUE_POP:
            truthiness = sym_truthiness(ctx, condition);
            return truthiness < 0 ? -1 : !truthiness;
        case _GUARD_IS_FALSE_POP:
            truthiness = sym_truthiness(ctx, condition);
            return truthiness < 0 ? -1 : truthiness;
        case _GUARD_IS_NONE_POP:
        case _GUARD_IS_NOT_NONE_POP: {
            PyTypeObject *type = sym_get_type(condition);
            if (type == NULL) {
                return -1;
            }
            return (type == &_PyNone_Type) == (opcode == _GUARD_IS_NOT_NONE_POP);
        }
        default:
            return -1;
    }
}

static int
run_method_block(
    JitOptContext *ctx,
    _PyUOpInstruction *input, int start, int end,
    _PyUOpInstruction *output, int output_capacity,
    MethodAnalysis *analysis, int *written)
{
    bool rewrite = analysis == NULL;
    assert(rewrite == (written != NULL));
    uint32_t opcode = UINT16_MAX;
    _PyBloomFilter *dependencies = ctx->dependencies;
    uop_buffer_init(&ctx->out_buffer, output, (uint32_t)output_capacity);
    JitOptRef *stack_pointer = ctx->frame->stack_pointer;

    for (int i = start; i < end; i++) {
        if (ctx->done) {
            if (rewrite) {
                if (ctx->out_buffer.next >= ctx->out_buffer.end) {
                    return 0;
                }
                *ctx->out_buffer.next++ = input[i];
            }
            continue;
        }

        _PyUOpInstruction *this_instr = &input[i];
        int oparg = this_instr->oparg;
        opcode = this_instr->opcode;
        if (!CURRENT_FRAME_IS_INIT_SHIM()) {
            stack_pointer = ctx->frame->stack_pointer;
        }
        int jump_is_taken = -1;
        if (this_instr->format == UOP_FORMAT_JUMP &&
            (opcode == _GUARD_IS_TRUE_POP ||
             opcode == _GUARD_IS_FALSE_POP ||
             opcode == _GUARD_IS_NONE_POP ||
             opcode == _GUARD_IS_NOT_NONE_POP))
        {
            jump_is_taken = method_jump_is_taken(ctx, opcode, stack_pointer[-1]);
        }
        DUMP_UOP(ctx, "abs", i, this_instr, stack_pointer);
        _PyUOpInstruction *out_ptr = ctx->out_buffer.next;

        if (rewrite && jump_is_taken >= 0) {
            if (ctx->out_buffer.end - out_ptr < 1 + jump_is_taken) {
                return 0;
            }
            // The condition is still consumed, but only one successor remains.
            _PyUOpInstruction pop = {
                .opcode = _POP_TOP,
                .format = UOP_FORMAT_TARGET,
                .target = this_instr->error_target,
            };
            optimize_pop_top(ctx, &pop, stack_pointer[-1]);
        }

        switch (opcode) {

#include "optimizer_cases.c.h"

            default:
                Py_UNREACHABLE();
        }

        if (ctx->contradiction || (ctx->done && !method_terminal(opcode))) {
            if (!rewrite) {
                ctx->contradiction = false;
                ctx->done = false;
                return 1;
            }
            ctx->out_buffer.next = out_ptr;
            if (ctx->out_buffer.next >= ctx->out_buffer.end) {
                return 0;
            }
            uint32_t target = this_instr->format == UOP_FORMAT_JUMP ? this_instr->error_target : this_instr->target;
            *ctx->out_buffer.next++ = (_PyUOpInstruction){
                .opcode = _DEOPT,
                .format = UOP_FORMAT_TARGET,
                .target = target,
            };
            ctx->contradiction = false;
            ctx->done = false;
            break;
        }
        if (ctx->out_buffer.next == out_ptr) {
            if (ctx->out_buffer.next >= ctx->out_buffer.end) {
                return 0;
            }
            *ctx->out_buffer.next++ = *this_instr;
        }
        if (ctx->out_of_space) {
            return 0;
        }
        assert(ctx->frame != NULL);
        if (!ctx->done && (!CURRENT_FRAME_IS_INIT_SHIM() || opcode == _RETURN_VALUE)) {
            ctx->frame->stack_pointer = stack_pointer;
        }
        DUMP_UOPS(ctx, "out", out_ptr, stack_pointer);

        if (rewrite && jump_is_taken > 0) {
            ADD_OP(_JUMP, 0, 0);
            goto block_done;
        }
        if (!rewrite && this_instr->format == UOP_FORMAT_JUMP && jump_is_taken != 0) {
            int target = this_instr->jump_target;
            assert(target < analysis->length && analysis->block_starts[target]);
            bool changed = false;
            // Generic iterators only push a value on their success edge.
            bool iterator_exit = opcode == _FOR_ITER_TIER_TWO ||
                                 opcode == _FOR_ITER_VIRTUAL_TIER_TWO ||
                                 opcode == _ITER_NEXT_INLINE;
            ctx->frame->stack_pointer -= iterator_exit;
            int status = block_state_merge(&analysis->states[target], ctx, &changed);
            ctx->frame->stack_pointer += iterator_exit;
            if (status <= 0) {
                return status;
            }
            if (changed) {
                schedule_block(analysis, target);
            }
            if (jump_is_taken > 0) {
                goto block_done;
            }
        }
    }
block_done:
    if (written != NULL) {
        *written = uop_buffer_length(&ctx->out_buffer);
    }
    return ctx->out_of_space ? 0 : 1;

error:
    if (opcode <= MAX_UOP_ID) {
        OPT_ERROR_IN_OPCODE(opcode);
    }
    return -1;
}

int
_Py_uop_analyze_and_optimize(
    PyFunctionObject *func,
    _PyUOpInstruction *input, int length,
    _PyUOpInstruction *output, int output_capacity,
    _PyBloomFilter *dependencies)
{
    OPT_STAT_INC(optimizer_attempts);
    assert(PyFunction_Check(func));
    assert(length > 0);
    int input_length = length;
    PyCodeObject *code = (PyCodeObject *)func->func_code;
    UOpBlockState *states = PyMem_Calloc((size_t)length, sizeof(*states));
    uint8_t *block_starts = PyMem_Malloc((size_t)length);
    int *worklist = PyMem_Malloc((size_t)length * sizeof(*worklist));
    uint16_t *index_map = PyMem_Malloc((size_t)length * sizeof(*index_map));
    _PyUOpInstruction *working = PyMem_Malloc((size_t)length * sizeof(*working));
    JitOptContext *ctx = PyMem_Malloc(sizeof(*ctx));
    bool allocation_failed = states == NULL || block_starts == NULL || worklist == NULL || index_map == NULL || working == NULL || ctx == NULL;
    if (allocation_failed) {
        PyErr_NoMemory();
        length = -1;
        goto done;
    }

    PyInterpreterState *interp = _PyInterpreterState_GET();
    _PyOnceFlag_CallOnce(&interp->dict_state.watcher_setup_once, _setup_optimizer_watchers, NULL);
    uop_find_block_starts(input, length, block_starts);
    for (int i = 0; i < length; i++) {
        index_map[i] = UINT16_MAX;
    }

    _Py_uop_abstractcontext_init(ctx, dependencies);
    _Py_UOpsAbstractFrame *entry_frame = _Py_uop_frame_new(ctx, code, NULL, 0);
    if (entry_frame == NULL) {
        _Py_uop_abstractcontext_fini(ctx);
        length = 0;
        goto done;
    }
    // Methods enter before MAKE_CELL/COPY_FREE_VARS, with only arguments set.
    int initialized_locals = code->co_argcount + code->co_kwonlyargcount +
                             !!(code->co_flags & CO_VARARGS) +
                             !!(code->co_flags & CO_VARKEYWORDS);
    for (int i = initialized_locals; i < code->co_nlocalsplus; i++) {
        sym_set_null(entry_frame->locals[i]);
    }
    entry_frame->func = func;
    ctx->curr_frame_depth++;
    ctx->frame = entry_frame;
    bool changed = false;
    int status = block_state_merge(&states[0], ctx, &changed);
    if (status <= 0) {
        _Py_uop_abstractcontext_fini(ctx);
        length = status;
        goto done;
    }
    assert(changed);
    _Py_uop_abstractcontext_fini(ctx);

    MethodAnalysis analysis = {
        .states = states,
        .block_starts = block_starts,
        .worklist = worklist,
        .length = length,
    };
    schedule_block(&analysis, 0);
    while (analysis.count != 0) {
        int start = take_block(&analysis);
        int end = method_block_end(analysis.block_starts, start, analysis.length);
        if (!block_state_materialize(&states[start], ctx, dependencies)) {
            _Py_uop_abstractcontext_fini(ctx);
            length = 0;
            goto done;
        }
        memcpy(working, input, (size_t)length * sizeof(*working));
        status = run_method_block(ctx, working, start, end, output, output_capacity, &analysis, NULL);
        _Py_uop_abstractcontext_fini(ctx);
        if (status <= 0) {
            length = status;
            goto done;
        }
    }

    int output_length = 0;
    for (int start = 0; start < input_length;) {
        assert(output_length <= output_capacity);
        assert(block_starts[start]);
        int end = method_block_end(block_starts, start, input_length);
        if (states[start].frames == NULL) {
            start = end;
            continue;
        }
        if (output_length > UINT16_MAX) {
            length = 0;
            goto done;
        }
        index_map[start] = (uint16_t)output_length;
        int written = 0;
        if (!block_state_materialize(&states[start], ctx, dependencies)) {
            _Py_uop_abstractcontext_fini(ctx);
            length = 0;
            goto done;
        }
        memcpy(working, input, (size_t)input_length * sizeof(*working));
        _PyUOpInstruction *block_output = &output[output_length];
        int block_capacity = output_capacity - output_length;
        status = run_method_block(ctx, working, start, end, block_output, block_capacity, NULL, &written);
        _Py_uop_abstractcontext_fini(ctx);
        if (status <= 0) {
            length = status;
            goto done;
        }
        output_length += written;
        start = end;
    }
    if (output_length > UINT16_MAX) {
        length = 0;
        goto done;
    }
    for (int i = 0; i < output_length; i++) {
        if (output[i].format != UOP_FORMAT_JUMP) {
            continue;
        }
        int target = output[i].jump_target;
        if (target >= input_length || index_map[target] == UINT16_MAX) {
            length = 0;
            goto done;
        }
        output[i].jump_target = index_map[target];
    }
    length = output_length;
    OPT_STAT_INC(optimizer_successes);

done:
    block_states_free(states, input_length);
    PyMem_Free(block_starts);
    PyMem_Free(worklist);
    PyMem_Free(index_map);
    PyMem_Free(working);
    PyMem_Free(ctx);
    if (length == 0 && PyErr_Occurred()) {
        PyErr_Clear();
    }
    return length;
}

#endif /* _Py_TIER2 */
