"""Exercise the actual CUDA branch cursor on a CPU with mocked expression domains."""
import pathlib
import subprocess
import tempfile
import unittest

REPO = pathlib.Path(__file__).resolve().parents[1]
SOURCE = REPO / "tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUFiniteSafetyTla.cu"
SAMPLE_STUBS = r'''
#include "GpuFiniteSafetyComputePlan.h"
static void gpuSafetySampleAdd(int, unsigned long long = 1) {}
struct GpuSafetySampleTimer { explicit GpuSafetySampleTimer(int) {} };
struct StubSample { int stage; };
inline StubSample* gpuSafetyCurrentSample() { return nullptr; }
inline void gpuSafetyFailureContext(int, int) {}
inline void gpuSafetyFailureOperation(int, int = -1, int = -1) {}
inline void gpuSafetyCaptureFailure(int, int, int, const long long*, const long long*, int, const long long*, int, int) {}
template<typename T, typename U> T atomicAdd(T*, U);
'''


def function(source, marker):
    start = source.index(marker)
    body = source.index("{", start)
    depth = 1
    end = body + 1
    while depth:
        depth += (source[end] == "{") - (source[end] == "}")
        end += 1
    return source[start:end]


class NativeActionTest(unittest.TestCase):
    def test_actual_prepared_message_guard_preserves_order_and_dependencies(self):
        source = SOURCE.read_text()
        start = source.index("struct GpuSafetyFilterPlan {")
        end = source.index("static GpuSafetyFilterMemo*", start)
        code = SAMPLE_STUBS + r'''
#include <cassert>
#include <algorithm>
#include "GpuFiniteSafetyActionPlan.h"
#define __device__
#define __noinline__
static const int GPU_TLA_IR_STATUS_OK=0, GPU_TLA_IR_STATUS_TYPE_ERROR=1, GPU_TLA_IR_STATUS_HEAP_OVERFLOW=2;
static const int GPU_TLA_TAG_SET_ENUM=3, GPU_SAFETY_SET_NORMALIZED=1, GPU_SAFETY_EXPRESSION_MEMO_SLOTS=4096;
template<typename T, typename U> T atomicAdd(T* p, U v) { T old=*p; *p+=v; return old; }
template<typename T> T atomicCAS(T* p, T old, T v) { T prior=*p; if (*p==old) *p=v; return prior; }
template<typename T> T atomicExch(T* p, T v) { T prior=*p; *p=v; return prior; }
static void __threadfence() {}
static unsigned long long gpuTlaMix64(unsigned long long key) { return key*31+17; }
struct GpuTlaValueRef { const long long* heap; int offset; };
static long long gpuTlaMakeHeader(int, int size, int) { return size; }
static int gpuTlaArity(long long header) { return (int) header; }
static bool gpuTlaAllocWords(long long*, int* top, int cap, int n, int* out) {
    if (*top > cap-n) return false;
    *out=*top; *top+=n; return true;
}
static bool gpuTlaEnumChoiceOffset(long long* heap, int*, int, GpuTlaValueRef domain, int i, int* out) {
    *out=(int) heap[domain.offset+1+i]; return true;
}
static int evaluations, failChoice=-1;
static int gpuSafetyDirectEquality(const gpu_safety_compute::Equality&, long long*, int,
        const long long* current, const long long*, const long long* locals, int, long long* keep) {
    evaluations++; if (locals[40]==failChoice) return GPU_TLA_IR_STATUS_TYPE_ERROR;
    *keep=locals[40]>=current[0]; return 0;
}
'''
        code += source[start:end].replace("static GpuSafetyGuardPlan* gSafetyGuardPlans = NULL;", "") + "\nstatic GpuSafetyFilterMemo* dSafetyFilterMemo;\n"
        for marker in ("__device__ GpuSafetyFilterMemo* gpuSafetyFilterLookup(",
                       "__device__ void gpuSafetyFilterPublish(",
                       "__device__ __noinline__ int gpuSafetyPrepareMessageGuard("):
            code += function(source, marker) + "\n"
        code += r'''
int main() {
    GpuSafetyFilterMemo entries[GPU_SAFETY_EXPRESSION_MEMO_SLOTS]={}; dSafetyFilterMemo=entries;
    GpuSafetyGuardPlan plans[1]={}; dSafetyGuardPlans=plans;
    plans[0].direct.enabled=true; plans[0].bound=40;
    plans[0].filter.start=-1; plans[0].filter.dependencies.enabled=true;
    plans[0].filter.dependencies.inputs=1; plans[0].filter.dependencies.input[0]=0;
    long long heap[128]={}, current[]={2}, next[]={0}, locals[64]={};
    heap[10]=3; heap[11]=1; heap[12]=2; heap[13]=3; locals[40]=77;
    const long long ops[]={GPU_TLA_SUCC_FILTER,0,0};
    int top=32, domain=10, size=3, guard=-1;
    auto prepare=[&]() { return gpuSafetyPrepareMessageGuard(ops,0,heap,&top,128,
        current,next,1,locals,40,&domain,&size,&guard); };
    assert(prepare()==0 && size==2 && heap[domain+1]==2 && heap[domain+2]==3);
    assert(guard==0 && locals[40]==77 && evaluations==3);
    int result=domain, savedTop=top; domain=10; size=3; guard=-1; locals[40]=99;
    assert(prepare()==0 && domain==result && top==savedTop && evaluations==3 && locals[40]==99);
    current[0]=3; domain=10; size=3;
    assert(prepare()==0 && size==1 && heap[domain+1]==3 && evaluations==6);
    std::fill(entries,entries+GPU_SAFETY_EXPRESSION_MEMO_SLOTS,GpuSafetyFilterMemo{});
    failChoice=2; domain=10; size=3; guard=-1;
    assert(prepare()==1 && guard==-1 && locals[40]==99);
    failChoice=-1; domain=10; size=3; assert(prepare()==0 && size==1);
    std::fill(entries,entries+GPU_SAFETY_EXPRESSION_MEMO_SLOTS,GpuSafetyFilterMemo{});
    top=128; domain=10; size=3; guard=-1; assert(prepare()==2 && guard==-1);
}
'''
        with tempfile.TemporaryDirectory(prefix="tlc-safety-message-") as directory:
            root = pathlib.Path(directory)
            (root / "message.cpp").write_text(code)
            subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                "-I" + str(SOURCE.parent), str(root / "message.cpp"), "-o", str(root / "message")], check=True)
            subprocess.run([str(root / "message")], check=True)

    def test_actual_direct_equality_preserves_bindings_and_errors(self):
        source = SOURCE.read_text()
        code = r'''
#include <cassert>
#include <cstdio>
#include "GpuFiniteSafetyComputePlan.h"
#define __device__
static const int GPU_TLA_IR_LOAD_VAR = 2, GPU_TLA_IR_LOAD_NEXT_VAR = 3, GPU_TLA_IR_LOAD_LOCAL = 41;
static const int GPU_TLA_IR_STATUS_OK = 0, GPU_TLA_IR_STATUS_TYPE_ERROR = 1, GPU_TLA_IR_STATUS_APPLY_FAILED = 2;
struct GpuTlaValueRef { const long long* heap; int offset; };
static const int GPU_TLA_TAG_INT = 1;
static long long gpuTlaHeader(GpuTlaValueRef v) { return v.heap[v.offset]; }
static int gpuTlaTag(long long) { return GPU_TLA_TAG_INT; }
static int gpuTlaSignedAux(long long h) { return (int) h; }
static int reads;
static bool gpuTlaRecordSelectByField(GpuTlaValueRef base, long long field, GpuTlaValueRef* value) {
    reads++;
    if (field != 11 || base.offset != 10) return false;
    *value = {base.heap, 2}; return true;
}
static bool gpuTlaContainsLazyValue(GpuTlaValueRef value) { return value.heap[value.offset] < 0; }
static bool gpuTlaEqualsDispatch(GpuTlaValueRef a, GpuTlaValueRef b) { return a.heap[a.offset] == b.heap[b.offset]; }
'''
        code += function(source, "__device__ int gpuSafetyReadPath(") + "\n"
        code += function(source, "__device__ int gpuSafetyDirectEquality(") + r'''
int main() {
    long long heap[20] = {}, current[] = {2}, next[] = {3}, locals[64] = {};
    heap[2] = 77; heap[3] = 88; locals[4] = 10;
    const long long code[] = {41, 4, 36, 11, 2, 0, 4, 0, 17, 0};
    auto plan = gpu_safety_compute::equality(code, 10, 1, 20);
    assert(plan.enabled);
    long long keep = 0;
    assert(gpuSafetyDirectEquality(plan, heap, 20, current, next, locals, 64, &keep) == 0 && keep && reads == 1);
    plan.right.opcode = 3;
    assert(gpuSafetyDirectEquality(plan, heap, 20, current, next, locals, 64, &keep) == 0 && !keep);
    plan.negate = true;
    assert(gpuSafetyDirectEquality(plan, heap, 20, current, next, locals, 64, &keep) == 0 && keep);
    heap[3] = -1;
    assert(gpuSafetyDirectEquality(plan, heap, 20, current, next, locals, 64, &keep) == 1);
    plan.left.fields[0] = 12;
    assert(gpuSafetyDirectEquality(plan, heap, 20, current, next, locals, 64, &keep) == 2);
    locals[4] = -1;
    assert(gpuSafetyDirectEquality(plan, heap, 20, current, next, locals, 64, &keep) == 1);
    std::puts("Direct equality: field reads, current/next/local bindings, lazy-type and missing-field errors passed");
}
'''
        with tempfile.TemporaryDirectory(prefix="tlc-safety-direct-") as directory:
            root = pathlib.Path(directory)
            (root / "direct.cpp").write_text(code)
            subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                "-Wno-unknown-pragmas", "-I" + str(SOURCE.parent), str(root / "direct.cpp"), "-o", str(root / "direct")], check=True)
            subprocess.run([str(root / "direct")], check=True)

    def test_actual_short_except_matches_full_path_and_cannot_escape_scratch(self):
        source = SOURCE.read_text()
        code = r'''
#include <algorithm>
#include <cassert>
#include <cstdio>
#define __device__
#define __noinline__
struct GpuTlaValueRef { const long long* heap; int offset; };
static const int GPU_TLA_TAG_TUPLE = 1, GPU_TLA_TAG_FCN_RCD = 2, GPU_TLA_TAG_RECORD = 3, GPU_TLA_TAG_INT = 4;
static const int GPU_TLA_FCN_DOMAIN_INTERVAL = 1, GPU_TLA_FCN_DOMAIN_EXPLICIT = 0;
static bool dSafetyCollectionIR = true, dSafetyProfile = false, dSafetyComputePrepared = true;
static unsigned long long dSafetyCollectionCalls[3];
static long long gpuTlaMakeHeader(int tag, int arity, unsigned int aux) { return tag | (arity << 8) | ((long long) aux << 32); }
static int gpuTlaTag(long long header) { return header & 255; }
static int gpuTlaArity(long long header) { return (header >> 8) & 65535; }
static unsigned int gpuTlaAux(long long header) { return header >> 32; }
static int gpuTlaSignedAux(long long header) { return (int) gpuTlaAux(header); }
static long long gpuTlaHeader(GpuTlaValueRef value) { return value.heap[value.offset]; }
static long long gpuTlaPayload(GpuTlaValueRef value, int i) { return value.heap[value.offset + 1 + i]; }
static GpuTlaValueRef gpuTlaChild(GpuTlaValueRef value, int i) { return {value.heap, (int) gpuTlaPayload(value, i)}; }
static bool gpuTlaRecordFieldMatches(long long field, GpuTlaValueRef key) { return field == gpuTlaAux(gpuTlaHeader(key)); }
static bool gpuTlaEqualsDispatch(GpuTlaValueRef a, GpuTlaValueRef b) { return gpuTlaHeader(a) == gpuTlaHeader(b); }
static bool gpuTlaAllocWords(long long*, int* top, int capacity, int count, int* offset) {
    if (*top > capacity - count) return false;
    *offset = *top; *top += count; return true;
}
template<typename T, typename U> static T atomicAdd(T* p, U value) { T old = *p; *p += value; return old; }
'''
        code += "template<int Capacity>\n" + function(source, "__device__ __noinline__ bool gpuSafetyExceptUpdateBounded(") + "\n"
        code += function(source, "__device__ __noinline__ bool gpuSafetyExceptUpdateIterative(") + r'''
int main() {
    long long heap[128] = {};
    heap[0] = gpuTlaMakeHeader(4, 0, 10); heap[1] = gpuTlaMakeHeader(4, 0, 20);
    heap[3] = gpuTlaMakeHeader(3, 2, 0); heap[4] = 11; heap[5] = 12; heap[6] = 0; heap[7] = 1;
    heap[8] = gpuTlaMakeHeader(1, 2, 0); heap[9] = 3; heap[10] = 1;
    heap[20] = gpuTlaMakeHeader(4, 0, 11); heap[22] = gpuTlaMakeHeader(4, 0, 1); heap[23] = gpuTlaMakeHeader(4, 0, 99);
    const int path[] = {22, 20};
    long long full[128]; std::copy(heap, heap + 128, full);
    int shortTop = 64, fullTop = 64, error = 0;
    GpuTlaValueRef a, b;
    assert(gpuSafetyExceptUpdateIterative(heap, &shortTop, 128, {heap, 8}, path, 2, {heap, 23}, &a, &error));
    assert(gpuSafetyExceptUpdateBounded<32>(full, &fullTop, 128, {full, 8}, path, 2, {full, 23}, &b, &error));
    assert(shortTop == fullTop && a.offset == b.offset && std::equal(heap, heap + shortTop, full));
    assert(a.heap == heap && heap[a.offset + 1] == 64 && heap[64 + 3] == 23);
    assert(heap[6] == 0 && heap[9] == 3); // Original containers were not mutated.
    shortTop = 64;
    assert(gpuSafetyExceptUpdateIterative(heap, &shortTop, 128, {heap, 8}, path, 2, {heap, 0}, &a, &error));
    assert(shortTop == 64 && a.offset == 8);
    shortTop = 64;
    assert(!gpuSafetyExceptUpdateIterative(heap, &shortTop, 64, {heap, 8}, path, 2, {heap, 23}, &a, &error));
    assert(shortTop == 64);
    assert(!gpuSafetyExceptUpdateBounded<4>(heap, &shortTop, 128, {heap, 8}, path, 5, {heap, 23}, &a, &error) && error == 1);
    std::puts("Short EXCEPT: full-path equivalence, persistent output ownership, unchanged source and capacity passed");
}
'''
        with tempfile.TemporaryDirectory(prefix="tlc-safety-except-") as directory:
            root = pathlib.Path(directory)
            (root / "except.cpp").write_text(code)
            subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                str(root / "except.cpp"), "-o", str(root / "except")], check=True)
            subprocess.run([str(root / "except")], check=True)

    def test_actual_filter_index_full_dependencies_publication_and_reset(self):
        source = SOURCE.read_text()
        start = source.index("struct GpuSafetyFilterPlan {")
        end = source.index("static GpuSafetyFilterMemo*", start)
        code = r'''
#include <algorithm>
#include <cassert>
#include <cstdio>
#include "GpuFiniteSafetyActionPlan.h"
#define __device__
static const int GPU_SAFETY_EXPRESSION_MEMO_SLOTS = 4096;
template<typename T> T atomicCAS(T* p, T old, T value) { T prior = *p; if (*p == old) *p = value; return prior; }
template<typename T> T atomicExch(T* p, T value) { T prior = *p; *p = value; return prior; }
static void __threadfence() {}
static unsigned long long gpuTlaMix64(unsigned long long key) { return key * 31 + 17; }
'''
        code += source[start:end].replace("static GpuSafetyGuardPlan* gSafetyGuardPlans = NULL;", "")
        code += "static GpuSafetyFilterMemo* dSafetyFilterMemo;\n"
        code += function(source, "__device__ GpuSafetyFilterMemo* gpuSafetyFilterLookup(") + "\n"
        code += function(source, "__device__ void gpuSafetyFilterPublish(") + r'''
int main() {
    GpuSafetyFilterMemo entries[GPU_SAFETY_EXPRESSION_MEMO_SLOTS] = {};
    dSafetyFilterMemo = entries;
    const long long predicate[] = {41, 2, 36, 10, 2, 0, 3, 1, 41, 3, 4, 0, 17, 0};
    GpuSafetyFilterPlan plan = {7, 14, gpu_safety_action::filterDependencies(predicate, 14, 2, 2)};
    assert(plan.dependencies.enabled && plan.dependencies.inputs == 3);
    long long current[] = {3, 0}, next[] = {0, 4}, locals[64] = {}, key[8];
    locals[3] = 5;
    GpuSafetyFilterMemo* reserved = nullptr;
    auto lookup = [&](int domain, bool countOnly) {
        return gpuSafetyFilterLookup(plan, domain, current, next, locals, countOnly, key, &reserved);
    };
    assert(!lookup(11, true) && reserved == nullptr); // Count-only misses allocate no index.
    assert(!lookup(11, false) && reserved != nullptr);
    auto* first = reserved;
    // Unpublished/error results are not reused or waited upon.
    assert(!lookup(11, false));
    gpuSafetyFilterPublish(first, plan, 11, 99, 77, key);
    auto* hit = lookup(11, true);
    assert(hit == first && hit->result == 99 && hit->last == 77 && reserved == nullptr);
    locals[2] = 999; // The bound element's entry value is irrelevant.
    assert(lookup(11, false) == first);
    locals[3] = 6; assert(!lookup(11, false)); locals[3] = 5;
    current[0] = 8; assert(!lookup(11, false)); current[0] = 3;
    next[1] = 8; assert(!lookup(11, false)); next[1] = 4;
    assert(!lookup(12, false));
    plan.start++; assert(!lookup(11, false)); plan.start--;
    assert(lookup(11, false) == first);
    std::fill(entries, entries + GPU_SAFETY_EXPRESSION_MEMO_SLOTS, GpuSafetyFilterMemo{});
    assert(!lookup(11, false)); // Identical offsets after heap reset must miss.
    for (auto& entry : entries) entry.ready = -1;
    assert(!lookup(11, false) && reserved == nullptr); // Bounded, nonblocking fallback.
    std::puts("Actual safety filter index: complete keys, bound dependency, publication and heap reset passed");
}
'''
        with tempfile.TemporaryDirectory(prefix="tlc-safety-filter-") as directory:
            root = pathlib.Path(directory)
            (root / "filter.cpp").write_text(SAMPLE_STUBS + code)
            subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                "-I" + str(SOURCE.parent), str(root / "filter.cpp"), "-o", str(root / "filter")], check=True)
            subprocess.run([str(root / "filter")], check=True)

    def test_actual_expression_memo_keys_bindings_and_replays_outputs(self):
        source = SOURCE.read_text()
        memo_start = source.index("struct GpuSafetyExpressionMemo {")
        memo_end = source.index("};", memo_start) + 2
        code = r'''
#include <algorithm>
#include <cassert>
#include <cstdio>
#include "GpuFiniteSafetyActionPlan.h"
#define __device__
static const int GPU_TLA_IR_STATUS_OK = 0, GPU_SAFETY_EXPRESSION_MEMO_SLOTS = 4096;
static bool dSafetyProfile = true;
static unsigned long long dSafetyExpressionHits, dSafetyExpressionMisses;
static int evaluations, evaluationStatus;
struct GpuSafetyExpressionTimer { explicit GpuSafetyExpressionTimer(int) {} };
struct GpuSafetyDirectExpr { int enabled; };
static GpuSafetyDirectExpr* dSafetyDirectExprs = nullptr;
template<typename T, typename U> T atomicAdd(T* p, U delta) { T old = *p; *p += delta; return old; }
template<typename T> T atomicCAS(T* p, T old, T value) { T previous = *p; if (*p == old) *p = value; return previous; }
template<typename T> T atomicExch(T* p, T value) { T old = *p; *p = value; return old; }
static void __threadfence() {}
static unsigned long long gpuTlaMix64(unsigned long long key) { return key * 31 + 17; }
static int gpuTlaEvalIrDevice(const long long*, int, long long*, const long long* current,
        const long long* next, int, long long* locals, int, long long* boolean,
        long long* offset, long long*, int*, int, bool) {
    evaluations++;
    if (evaluationStatus != 0) return evaluationStatus;
    *offset = current[0] * 10000 + next[1] * 100 + locals[3];
    *boolean = locals[3] > 0;
    // Empty/inactive arms do not necessarily write every declared output.
    if (locals[3] > 0) locals[6] = *offset + 1;
    return 0;
}
static int gpuSafetyEvalHot(const long long*, int, long long*, const long long*,
        const long long*, int, long long*, int, long long*, long long*, int*, int, bool) {
    assert(false); return 1;
}
static int gpuSafetyEvalDirect(const long long*, int, long long*, const long long*,
        const long long*, int, long long*, int, long long*, long long*) {
    assert(false); return 1;
}
'''
        code += source[memo_start:memo_end] + r'''
static gpu_safety_action::Dependencies* dSafetyExpressionPlans;
static GpuSafetyExpressionMemo* dSafetyExpressionMemo;
'''
        code += "static int* dSafetyExpressionKinds = nullptr;\n"
        code += function(source, "__device__ int gpuTlaEvalExprRefImpl(").replace("gpuTlaEvalExprRefImpl", "gpuTlaEvalExprRef") + r'''
int main() {
    long long program[64] = {2, 0, 3, 1, 41, 3, 52, 6};
    for (int pc = 8; pc < 64; pc += 2) program[pc] = 17;
    gpu_safety_action::Dependencies plans[] = {gpu_safety_action::dependencies(program, 64, 2)};
    assert(plans[0].enabled && plans[0].inputs == 4 && plans[0].outputs == 1);
    GpuSafetyExpressionMemo entries[GPU_SAFETY_EXPRESSION_MEMO_SLOTS] = {};
    dSafetyExpressionPlans = plans; dSafetyExpressionMemo = entries;
    long long current[] = {2, 0}, next[] = {0, 3}, locals[64], heap[1], starts[] = {0}, lens[] = {64};
    std::fill(locals, locals + 64, -1);
    locals[3] = 4; locals[6] = 19;
    long long offset = -1, boolean = 0; int top = 0;
    const auto run = [&]() { return gpuTlaEvalExprRef(program, starts, lens, 0, heap,
            current, next, 2, locals, 64, &offset, &boolean, &top, 1); };
    assert(run() == 0 && evaluations == 1 && offset == 20304 && boolean == 1 && locals[6] == 20305);
    locals[6] = 19; offset = -9; boolean = -9;
    assert(run() == 0 && evaluations == 1 && dSafetyExpressionHits == 1 && offset == 20304 && locals[6] == 20305);
    // Every current/next/local dependency participates in the complete key.
    locals[6] = 19; current[0] = 5;
    assert(run() == 0 && evaluations == 2 && offset == 50304);
    locals[6] = 19; next[1] = 7;
    assert(run() == 0 && evaluations == 3 && offset == 50704);
    locals[6] = 19; locals[3] = 8;
    assert(run() == 0 && evaluations == 4 && offset == 50708);
    locals[6] = 23;
    assert(run() == 0 && evaluations == 5);
    // Preserve unwritten output bindings for an empty/inactive expression arm.
    locals[3] = 0; locals[6] = 31;
    assert(run() == 0 && evaluations == 6 && boolean == 0 && locals[6] == 31);
    locals[6] = 32;
    assert(run() == 0 && evaluations == 7 && locals[6] == 32);
    locals[6] = 31;
    assert(run() == 0 && evaluations == 7 && locals[6] == 31);
    // Heap reuse clears the memo; identical offsets must be recomputed.
    std::fill(entries, entries + GPU_SAFETY_EXPRESSION_MEMO_SLOTS, GpuSafetyExpressionMemo{});
    assert(run() == 0 && evaluations == 8);
    locals[3] = 12; evaluationStatus = 9;
    assert(run() == 9 && evaluations == 9);
    evaluationStatus = 0;
    assert(run() == 0 && evaluations == 10);
    // Full or unpublished entries fall through without a publication spin.
    for (auto& entry : entries) entry.ready = -1;
    assert(run() == 0 && evaluations == 11);
    dSafetyExpressionPlans = nullptr;
    assert(run() == 0 && evaluations == 12);
    std::puts("Actual safety expression memo: complete bindings, output replay, heap reset and failure fallback passed");
}
'''
        with tempfile.TemporaryDirectory(prefix="tlc-safety-expression-") as directory:
            root = pathlib.Path(directory)
            (root / "expression.cpp").write_text(SAMPLE_STUBS + code)
            subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                "-I" + str(SOURCE.parent), str(root / "expression.cpp"), "-o", str(root / "expression")], check=True)
            subprocess.run([str(root / "expression")], check=True)

    def test_actual_normalization_and_union_retain_value_order(self):
        source = SOURCE.read_text()
        helpers = source[source.index("struct GpuSafetyDomainCache {"):source.index("struct GpuTlaLoopFrame {")]
        code = r'''
#include <algorithm>
#include <cassert>
#include <cstdio>
#include "GpuFiniteSafetyActionPlan.h"
#include "GpuFiniteSafetyTypeMemo.h"
#define __device__
#define __noinline__
struct GpuTlaValueRef { const long long* heap; int offset; };
struct GpuSemanticRef { const long long* heap; int offset; };
static const int GPU_TLA_TAG_SET_ENUM = 1, GPU_TLA_TAG_FUNCTION_SET = 2;
static const int GPU_TLA_IR_STATUS_OK = 0, GPU_TLA_IR_STATUS_HEAP_OVERFLOW = 1, GPU_TLA_IR_STATUS_TYPE_ERROR = 2;
static const int GPU_SAFETY_SET_NORMALIZED = 1, GPU_SAFETY_DOMAIN_MEMO_SLOTS = 8;
static bool dSafetyProfile = false, dSafetyActionDomains = true, dSafetyCollectionIR = true;
static bool comparable = true;
static unsigned long long dSafetyEnumComparisons, dSafetyEnumNormalizeCycles, dSafetyDomainHits, dSafetyCollectionCalls[3];
static gpu_safety_type::Entry* dSafetyDomainMemo = nullptr;
static unsigned long long clock64() { return 0; }
static unsigned long long gpuTlaMix64(unsigned long long key) { return key; }
template<typename T, typename U> T atomicAdd(T* p, U delta) { T previous = *p; *p += delta; return previous; }
template<typename T> T atomicCAS(T* p, T old, T value) { T previous = *p; if (old == *p) *p = value; return previous; }
template<typename T> T atomicExch(T* p, T value) { T previous = *p; *p = value; return previous; }
static void __threadfence() { }
static long long gpuTlaMakeHeader(int tag, int n, int aux) { return tag | ((long long) n << 8) | ((long long) aux << 32); }
static int gpuTlaTag(long long h) { return h & 255; }
static int gpuTlaArity(long long h) { return (h >> 8) & 0xffffff; }
static int gpuTlaAux(long long h) { return h >> 32; }
static long long gpuTlaHeader(GpuTlaValueRef value) { return value.heap[value.offset]; }
static long long gpuTlaPayload(GpuTlaValueRef value, int i) { return value.heap[value.offset + 1 + i]; }
static GpuTlaValueRef gpuTlaChild(GpuTlaValueRef value, int i) { return {value.heap, (int) gpuTlaPayload(value, i)}; }
static GpuSemanticRef semanticHeapRef(const long long* heap, int offset, int) { return {heap, offset}; }
static GpuSemanticRef semanticIntRef(int) { return {nullptr, 0}; }
static bool semanticCompare(GpuSemanticRef a, GpuSemanticRef b, int, int* result) {
    const long long left = a.heap[a.offset], right = b.heap[b.offset];
    if (!comparable && left != right) return false;
    *result = left < right ? -1 : (left > right ? 1 : 0); return true;
}
static bool gpuTlaContainsLazyValue(GpuTlaValueRef) { return false; }
static bool gpuTlaAllocWords(long long*, int* top, int capacity, int count, int* out) {
    if (*top > capacity - count) return false;
    *out = *top; *top += count; return true;
}
static bool semanticSetNext(GpuSemanticRef set, bool previous, GpuSemanticRef prev, int,
        GpuSemanticRef* out, bool) {
    bool found = false;
    const int n = gpuTlaArity(set.heap[set.offset]);
    for (int i = 0; i < n; i++) {
        const int offset = set.heap[set.offset + 1 + i];
        const long long value = set.heap[offset];
        if (previous && value <= prev.heap[prev.offset]) continue;
        if (!found || value < out->heap[out->offset]) { *out = {set.heap, offset}; found = true; }
    }
    return found;
}
static bool gpuTlaEnumSize(GpuTlaValueRef ref, int* size) {
    const int n = gpuTlaArity(gpuTlaHeader(ref)); *size = 0;
    for (int i = 0; i < n; i++) {
        bool duplicate = false;
        for (int j = 0; j < i; j++) duplicate |= ref.heap[gpuTlaChild(ref, j).offset] == ref.heap[gpuTlaChild(ref, i).offset];
        if (!duplicate) (*size)++;
    }
    return true;
}
'''
        code += helpers + r'''
int main() {
    long long heap[512] = {};
    heap[0] = 3; heap[1] = 1; heap[2] = 3; heap[3] = 2;
    heap[4] = 4; heap[5] = 2; heap[6] = 0;
    heap[10] = gpuTlaMakeHeader(1, 4, 0);
    for (int i = 0; i < 4; i++) heap[11 + i] = i;
    heap[20] = gpuTlaMakeHeader(1, 3, 0); heap[21] = 4; heap[22] = 5; heap[23] = 6;
    int top = 32;
    GpuSafetyDomainCache cache = {}; GpuTlaValueRef a, again, b;
    assert(gpuSafetyNormalizeDomain(heap, &top, 512, {heap, 10}, &cache, &a, 0, true) == 0);
    assert(gpuTlaArity(gpuTlaHeader(a)) == 3 && gpuTlaAux(gpuTlaHeader(a)) == 1);
    assert(heap[a.offset + 1] == 1 && heap[a.offset + 2] == 3 && heap[a.offset + 3] == 0);
    const int before = top;
    assert(gpuSafetyNormalizeDomain(heap, &top, 512, {heap, 10}, &cache, &again, 0, true) == 0);
    assert(top == before && again.offset == a.offset);
    assert(gpuSafetyMergeUnion(heap, &top, 512, {heap, 10}, {heap, 20}, &cache, &b) == 0);
    assert(gpuTlaArity(gpuTlaHeader(b)) == 5);
    for (int i = 0; i < 5; i++) assert(heap[gpuTlaChild(b, i).offset] == i);
    assert(heap[10] == gpuTlaMakeHeader(1, 4, 0));
    // Same expression with a different evaluated domain must not hit the old view.
    assert(gpuSafetyNormalizeDomain(heap, &top, 512, {heap, 20}, &cache, &again, 0, true) == 0);
    assert(again.offset != a.offset && heap[gpuTlaChild(again, 0).offset] == 0);
    // Reset offset caches after heap lifetime changes.
    cache.count = 0; heap[11] = 4;
    assert(gpuSafetyNormalizeDomain(heap, &top, 512, {heap, 10}, &cache, &again, 0, true) == 0);
    assert(heap[gpuTlaChild(again, 3).offset] == 4);
    assert(gpuSafetyMergeUnion(heap, &top, top, {heap, 10}, {heap, 20}, &cache, &b) == 1);
    // Empty function domains do not compare an unused, unordered range.
    heap[130] = gpuTlaMakeHeader(1, 0, 0);
    heap[135] = gpuTlaMakeHeader(1, 2, 0); heap[136] = 0; heap[137] = 1;
    heap[140] = gpuTlaMakeHeader(2, 2, 0); heap[141] = 130; heap[142] = 135;
    top = 150; cache.count = 0; comparable = false;
    assert(gpuSafetyNormalizeDomain(heap, &top, 512, {heap, 140}, &cache, &b, 0, true) == 0);
    assert(b.offset == 140 && top == 150);
    // Ordering failure in either normalization or merge requests original union.
    assert(gpuSafetyMergeUnion(heap, &top, 512, {heap, 135}, {heap, 130}, &cache, &b) == -1);
    assert(top == 150);
    heap[160] = gpuTlaMakeHeader(1, 1, 0); heap[161] = 0;
    heap[170] = gpuTlaMakeHeader(1, 1, 0); heap[171] = 1;
    top = 200; cache.count = 0;
    assert(gpuSafetyMergeUnion(heap, &top, 512, {heap, 160}, {heap, 170}, &cache, &b) == -1);
    assert(top == 200);
    std::puts("Actual safety domain/union: TLC order, binding separation, capacity, empty functions and union fallback passed");
}
'''
        with tempfile.TemporaryDirectory(prefix="tlc-safety-domain-") as directory:
            root = pathlib.Path(directory)
            (root / "domain.cpp").write_text(SAMPLE_STUBS + code)
            subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                "-I" + str(SOURCE.parent), str(root / "domain.cpp"), "-o", str(root / "domain")], check=True)
            subprocess.run([str(root / "domain")], check=True)

    def test_nested_dynamic_domains_preserve_all_candidates(self):
        source = SOURCE.read_text()
        cursor_start = source.index("struct GpuTlaNestedCursor {")
        cursor_end = source.index("};", cursor_start) + 2
        code = r'''
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <map>
#include <vector>
#include "GpuFiniteSafetyActionPlan.h"
#define __device__
#define __noinline__
static const int GPU_TLA_SUCC_STATUS_OK = 0, GPU_TLA_IR_STATUS_OK = 0;
static const int GPU_TLA_SUCC_STATUS_BAD_PROGRAM = 1, GPU_TLA_SUCC_STATUS_UNSUPPORTED_ENUM = 2;
static const int GPU_TLA_SUCC_STATUS_EVAL_FAILED = 3;
static const int GPU_TLA_SUCC_ENUM = 1, GPU_TLA_SUCC_ENUM_LOCAL = 2;
static const int GPU_TLA_SUCC_ENUM_LOCAL_NESTED = 3, GPU_TLA_SUCC_ENUM_NESTED = 4;
static const int GPU_TLA_SUCC_RELATION_EXISTS = 5, GPU_TLA_SUCC_ASSIGN = 6, GPU_TLA_SUCC_FILTER = 7;
struct GpuSafetyDomainCache { int source[8], normalized[8], count; };
struct GpuTlaValueRef { const long long* heap; int offset; };
static bool dSafetyActionDomains = false, dSafetySelectiveCandidates = false;
static std::map<int, std::vector<int>> domains;
static int domainEvaluations;
static int domain(const std::vector<int>& values) {
    const int id = (int) domains.size() + 1;
    domains[id] = values;
    return id;
}
static std::vector<int> ordered(int id) {
    std::vector<int> result = domains.at(id);
    std::sort(result.begin(), result.end());
    result.erase(std::unique(result.begin(), result.end()), result.end());
    return result;
}
static bool gpuTlaEnumSize(GpuTlaValueRef ref, int* size) { *size = (int) ordered(ref.offset).size(); return true; }
static bool gpuTlaEnumChoiceOffset(long long*, int*, int, GpuTlaValueRef ref, int choice, int* result) {
    *result = ordered(ref.offset).at(choice); return true;
}
static int gpuSafetyNormalizeDomain(long long*, int*, int, GpuTlaValueRef ref,
        GpuSafetyDomainCache*, GpuTlaValueRef* result, int, bool) {
    *result = {ref.heap, domain(ordered(ref.offset))}; return 0;
}
static int gpuTlaSuccStatusForEval(int status) { return status; }
static int gpuTlaRelationExistsNoNested(const long long*, int, int, const long long*, int,
        const long long*, const long long*, const long long*, long long*, const long long*,
        int, int*, int, bool*) { assert(false); return 1; }
static int gpuTlaEvalExprRef(const long long*, const long long*, const long long*, int expr,
        long long*, const long long* current, const long long*, int, long long* locals, int,
        long long* offset, long long* boolean, int*, int) {
    if (expr == 0) *offset = domain({3, 1, 3, 2});
    else if (expr == 1) { domainEvaluations++; *offset = domain(locals[0] == 2 ? std::vector<int>{}
            : std::vector<int>{(int) locals[0] + 10, 5, 5}); }
    else if (expr == 2) *boolean = !(locals[0] == 1 && locals[1] == 5);
    else if (expr == 3) *offset = current[0] * 1000 + locals[0] * 100 + locals[1];
    else if (expr == 4) *offset = 42;
    else if (expr == 5) *offset = domain({});
    else if (expr == 6) { std::vector<int> values; for (int i = 0; i < 41; i++) values.push_back(i); *offset = domain(values); }
    else if (expr == 7) *offset = locals[0];
    else if (expr == 8) {
        std::vector<int> values;
        const int count = locals[0] == 1 ? 2 : locals[0] == 2 ? 0 : 41;
        for (int i = 0; i < count; i++) values.push_back(i);
        *offset = domain(values);
    }
    else if (expr == 9) *offset = domain(locals[1] % 11 == 0 ? std::vector<int>{} : std::vector<int>{4, 2});
    else if (expr == 10) *offset = current[0] * 1000000 + locals[0] * 10000 + locals[1] * 100 + locals[2];
    else if (expr == 11) *boolean = locals[0] == 3;
    else if (expr == 12) *offset = domain(locals[0] == 1 ? std::vector<int>{2, 4} : std::vector<int>{5});
    else if (expr == 13) *offset = locals[0] * 1000000 + locals[1] * 100 + locals[2];
    else assert(false);
    return 0;
}
'''
        code += source[cursor_start:cursor_end] + "\n"
        for marker in ("__device__ void gpuTlaNestedCursorInit(",
                       "__device__ bool gpuTlaNestedCursorAdvance(",
                       "__device__ __noinline__ int gpuTlaNextBranchCandidate("):
            code += function(source, marker) + "\n"
        code += r'''
#include <set>
#define __global__
using std::min;
struct Dim { int x; };
static Dim blockIdx{0}, blockDim{128}, threadIdx{0}, gridDim{1};
static int* dSafetyPreparePoints;
static const int GPU_TLA_SUCC_STATUS_CAPACITY_EXCEEDED = 8;
struct GpuSafetyActionSample { GpuSafetyActionSample(int, int, bool, int) {} };
static int gpuSafetyPrepareMessageGuard(const long long*, int, long long*, int*, int,
        const long long*, const long long*, int, long long*, int, int*, int*, int*) { return 0; }
struct GpuCheckedEdgeControl { int successors[4] = {}; };
template<typename T, typename U> T atomicAdd(T* p, U value) { T old = *p; *p += value; return old; }
template<typename T> T atomicCAS(T* p, T old, T value) { T prior = *p; if (*p == old) *p = value; return prior; }
template<typename T> T atomicExch(T* p, T value) { T prior = *p; *p = value; return prior; }
static std::set<long long> visitedValues;
static int genericCheckedStageExplicitEdge(const long long*, int, const long long*, int,
        const long long*, const long long*, const long long*, long long*, const long long*,
        const long long* next, int, int source, int*, int, unsigned long long*, int, int*,
        int*, GpuCheckedEdgeControl* control, bool* inserted) {
    control->successors[source]++;
    *inserted = visitedValues.insert(next[0]).second;
    return 1;
}
'''
        code += "static constexpr int GPU_SAFETY_CHECK_CAPACITY = 262144;\n"
        code += "struct GpuSafetyCheckCandidate { int source, branch, roots[16]; };\n"
        code += "static GpuSafetyCheckCandidate* dSafetyCheckCandidates; static int* dSafetyCheckCount;\n"
        code += "template<bool Deferred>\n" + function(source, "__device__ int gpuSafetySubmitCandidate(") + "\n"
        for marker in ("__global__ void gpuSafetyPrepareActionsKernel(",
                       "__global__ void gpuSafetyPreparedTaskCountKernel(",
                       "__global__ void gpuSafetyPreparedCandidatesKernel("):
            code += ("template<bool Deferred = false>\n" if "PreparedCandidatesKernel" in marker else "") + function(source, marker) + "\n"
        code += r'''
static std::vector<long long> candidates(const std::vector<long long>& ops, int lanes, bool normalized, int split = 0) {
    dSafetyActionDomains = normalized;
    std::vector<long long> result;
    for (int lane = 0; lane < lanes; lane++) {
        GpuTlaNestedCursor cursor;
        gpuTlaNestedCursorInit(&cursor, lane, lanes, split);
        long long current[1] = {1}, target[1], locals[64], heap[1]; int top = 0;
        int attempts = 0;
        while (true) {
            assert(++attempts < 100);
            bool produced;
            const int status = gpuTlaNextBranchCandidate(nullptr, 0, ops.data(), ops.size(), 0,
                    ops.size() / 3, nullptr, nullptr, nullptr, heap, current, 1, &top, 1,
                    &cursor, target, locals, false, &produced);
            assert(status == 0);
            if (!produced) break;
            result.push_back(target[0]);
        }
    }
    std::sort(result.begin(), result.end());
    return result;
}
static std::vector<long long> preparedCandidates(const std::vector<long long>& ops, int point, int chunk) {
    dSafetyActionDomains = true;
    long long current[1] = {1}, target[1], locals[64], heap[1]; int top = 0;
    GpuTlaNestedCursor prepareCursor; gpuTlaNestedCursorInit(&prepareCursor);
    std::vector<gpu_safety_compute::Prepared> descriptors;
    while (true) {
        bool produced;
        const auto status = gpuTlaNextBranchCandidate(nullptr, 0, ops.data(), ops.size(), 0, ops.size() / 3,
                nullptr, nullptr, nullptr, heap, current, 1, &top, 1, &prepareCursor,
                target, locals, false, &produced, nullptr, 0, point);
        assert(status == 0);
        if (!produced) break;
        gpu_safety_compute::Prepared prepared = {};
        prepared.resume = point; prepared.domain = prepareCursor.preparedDomain; prepared.size = prepareCursor.preparedSize;
        prepared.next[0] = target[0];
        std::copy(locals, locals + 64, prepared.locals);
        descriptors.push_back(prepared);
    }
    std::vector<long long> result;
    for (const auto& prepared : descriptors) for (int start = 0; start < prepared.size; start += chunk) {
        GpuTlaNestedCursor cursor; gpuTlaNestedCursorInit(&cursor, start, 1);
        while (true) {
            bool produced;
            const auto status = gpuTlaNextBranchCandidate(nullptr, 0, ops.data(), ops.size(), point,
                    ops.size() / 3 - point, nullptr, nullptr, nullptr, heap, current, 1, &top, 1,
                    &cursor, target, locals, false, &produced, &prepared, std::min(prepared.size, start + chunk));
            assert(status == 0);
            if (!produced) break;
            result.push_back(target[0]);
        }
    }
    std::sort(result.begin(), result.end());
    return result;
}
static void actualQueue(const std::vector<long long>& ops, int point, int expected) {
    int points[] = {point}, selected[] = {0}; dSafetyPreparePoints = points;
    const long long branches[] = {0, (long long) ops.size() / 3};
    int roots[] = {1, 1}, current[] = {0, 0, 0, 1}; // Equal states, distinct source ordinals in a nonzero batch.
    long long heap[1]; int top = 0, status = 0, overflow = 0, control[2] = {};
    using namespace gpu_safety_compute;
    std::vector<Prepared> descriptors(DescriptorCapacity);
    std::vector<unsigned long long> counts(DescriptorCapacity), ends(DescriptorCapacity);
    for (int thread = 0; thread < 2; thread++) {
        threadIdx.x = thread;
        gpuSafetyPrepareActionsKernel(branches, selected, 1, ops.data(), ops.size(), nullptr, nullptr, nullptr,
                heap, roots, current + 2, 2, 2, 1, &top, 1, &status, descriptors.data(), counts.data(), control);
    }
    assert(status == 0);
    unsigned long long sum = 0;
    for (int i = 0; i < DescriptorCapacity; i++) ends[i] = sum += counts[i];
    gpuSafetyPreparedTaskCountKernel(ends.data(), control, &status);
    assert(status == 0 && control[1] <= MaxTasks);
    int acceptedRoots[1000], accepted[1000], acceptedCount = 0, states = 0;
    unsigned long long generated = 0;
    GpuCheckedEdgeControl edges;
    visitedValues.clear();
    for (int thread = 0; thread < 128; thread++) {
        threadIdx.x = thread;
        gpuSafetyPreparedCandidatesKernel(branches, ops.data(), ops.size(), nullptr, nullptr, nullptr,
                heap, roots, current, 1, &top, 1, nullptr, 1, &overflow, &status, &generated,
                acceptedRoots, accepted, &acceptedCount, &states, 1000, &edges,
                descriptors.data(), ends.data(), control);
    }
    assert(status == 0 && !overflow);
    assert(generated == (unsigned long long) expected * 2 && states == expected && acceptedCount == expected);
    assert(edges.successors[0] == 0 && edges.successors[1] == 0);
    assert(edges.successors[2] == expected && edges.successors[3] == expected);
    ends.back() = MaxTasks + 1ULL;
    gpuSafetyPreparedTaskCountKernel(ends.data(), control, &status);
    assert(status == GPU_TLA_SUCC_STATUS_CAPACITY_EXCEEDED && control[1] == 0);
    status = 0; control[0] = DescriptorCapacity;
    threadIdx.x = 0;
    gpuSafetyPrepareActionsKernel(branches, selected, 1, ops.data(), ops.size(), nullptr, nullptr, nullptr,
            heap, roots, current + 2, 2, 2, 1, &top, 1, &status, descriptors.data(), counts.data(), control);
    assert(status == GPU_TLA_SUCC_STATUS_CAPACITY_EXCEEDED);
}
int main() {
    const std::vector<long long> nested = {3, 0, 0, 3, 1, 1, 7, 0, 2, 6, 0, 3};
    const auto expected = candidates(nested, 1, false);
    assert((expected == std::vector<long long>{1111, 1305, 1313}));
    domainEvaluations = 0;
    for (int chunk : {1, 2, 8, 64}) assert(preparedCandidates(nested, 1, chunk) == expected);
    assert(domainEvaluations == 12);
    for (int lanes : {1, 2, 4, 32}) assert(candidates(nested, lanes, true) == expected);
    const std::vector<long long> scalar = {6, 0, 4};
    for (int lanes : {1, 2, 4, 32}) assert((candidates(scalar, lanes, true) == std::vector<long long>{42}));
    const std::vector<long long> empty = {3, 0, 5, 6, 0, 4};
    for (int lanes : {1, 2, 4, 32}) assert(candidates(empty, lanes, true).empty());
    dSafetySelectiveCandidates = true;
    for (int lanes : {1, 2, 4, 32}) {
        assert(candidates(nested, lanes, true) == expected);
        assert((candidates(scalar, lanes, true) == std::vector<long long>{42}));
        assert(candidates(empty, lanes, true).empty());
    }
    const std::vector<long long> longDomain = {3, 0, 6, 6, 0, 7};
    const auto longExpected = candidates(longDomain, 1, true);
    assert(longExpected.size() == 41);
    for (int lanes : {2, 4, 32}) assert(candidates(longDomain, lanes, true) == longExpected);
    const std::vector<long long> variableInner = {3, 0, 0, 3, 1, 8, 6, 0, 3};
    const auto innerExpected = candidates(variableInner, 1, true, 1);
    assert(innerExpected.size() == 43);
    for (int lanes : {2, 4, 32}) assert(candidates(variableInner, lanes, true, 1) == innerExpected);
    const std::vector<long long> deeper = {3, 0, 0, 3, 1, 8, 3, 2, 9, 6, 0, 10};
    const auto deeperExpected = candidates(deeper, 1, true, 1);
    assert(deeperExpected.size() == 76);
    for (int lanes : {2, 4, 32}) assert(candidates(deeper, lanes, true, 1) == deeperExpected);
    for (int chunk : {1, 2, 8, 64}) assert(preparedCandidates(deeper, 1, chunk) == deeperExpected);
    const std::vector<long long> guarded = {3, 0, 0, 7, 0, 11, 3, 1, 8, 6, 0, 3};
    assert(preparedCandidates(guarded, 2, 8) == candidates(guarded, 1, true));
    const std::vector<long long> prefix = {3, 0, 0, 6, 0, 4, 3, 1, 8, 3, 2, 12, 6, 0, 13};
    for (int chunk : {1, 8, 64}) assert(preparedCandidates(prefix, 2, chunk) == candidates(prefix, 1, true));
    assert(preparedCandidates(empty, 0, 64).empty());
    actualQueue(nested, 1, 3);
    actualQueue(deeper, 1, 76);
    std::puts("Actual safety cursor: dynamic nested domains, empty domains, duplicates and scalar branches passed");
}
'''
        with tempfile.TemporaryDirectory(prefix="tlc-safety-cursor-") as directory:
            root = pathlib.Path(directory)
            (root / "cursor.cpp").write_text(SAMPLE_STUBS + code)
            subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                "-I" + str(SOURCE.parent), str(root / "cursor.cpp"), "-o", str(root / "cursor")], check=True)
            subprocess.run([str(root / "cursor")], check=True)


if __name__ == "__main__":
    unittest.main()
