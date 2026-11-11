#include SYMMETRY_SOURCE
#include "reference.cuh"
#include <fstream>
#include <stdexcept>
#include <climits>
#include <string>

static void need(bool ok, const char* why) { if (!ok) throw std::runtime_error(why); }
static void check(cudaError_t code, const char* why) {
    if (code != cudaSuccess) throw std::runtime_error(std::string(why) + ": " + cudaGetErrorString(code));
}
class Input {
    std::ifstream in;
public:
    explicit Input(const char* path): in(path, std::ios::binary) { need(in.good(), "open"); }
    unsigned long long word(int n) {
        unsigned long long v = 0;
        while (n--) { int c = in.get(); need(c != EOF, "truncated"); v = (v << 8) | (unsigned char)c; }
        return v;
    }
    int count(int cap = 1 << 26) { auto n = word(4); need(n <= (unsigned)cap, "count cap"); return n; }
    std::string name() { int n = count(1024); std::string s; while (n--) s.push_back(word(1)); return s; }
    void finish() { need(in.get() == EOF, "trailing data"); }
};
struct Result { unsigned long long fp, digest, cycles; int valid; };
__global__ void pairedReplay(const long long* heap, const long long* roots,
        int vars, int count, bool shared, Result* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    unsigned long long fp = 0, digest = 0, begin = clock64();
    bool valid = shared
        ? semanticCanonicalFingerprint(heap, roots + (size_t)i * vars, vars, &fp, &digest)
        : referenceCanonicalFingerprint(heap, roots + (size_t)i * vars, vars, &fp, &digest);
    out[i] = {fp, digest, clock64() - begin, valid};
}
int main(int argc, char** argv) {
    try {
        need(argc == 4, "fixture output repeats");
        int repeats = std::stoi(argv[3]); need(repeats > 0 && repeats <= 8, "repeat cap");
        Input in(argv[1]); need(in.word(4) == 0x53594d31, "magic");
        gSemanticPendingFpPolynomial = in.word(8);
        int strings = in.count(65536);
        for (int i = 0; i < strings; i++) {
            gSemanticPendingStringIds.push_back(in.word(8));
            gSemanticPendingStringTokens.push_back(in.count(INT_MAX));
            gSemanticPendingStringOffsets.push_back(gSemanticPendingStringChars.size());
            int n = in.count(); while (n--) gSemanticPendingStringChars.push_back(in.word(2));
        }
        gSemanticPendingStringOffsets.push_back(gSemanticPendingStringChars.size());
        gSemanticPendingModelCount = in.count(65536);
        for (int i = 0; i < gSemanticPendingModelCount; i++) {
            gSemanticPendingModelStrings.push_back(in.word(8));
            gSemanticPendingModelTypes.push_back(in.count(INT_MAX));
        }
        int perms = in.count(65536); need(perms > 0, "permutations");
        for (int i = 0; i < perms * gSemanticPendingModelCount; i++)
            gSemanticPendingPermutations.push_back(in.count());
        gSemanticPendingEnabled = true; gSemanticPendingPermutationCount = perms;
        gSemanticPendingPageShift = 12; gGenericHashCapacity = 4096;
        check(cudaSetDevice(0), "device");
        check(cudaDeviceSetLimit(cudaLimitStackSize, 98304), "stack");
        size_t stack = 0; check(cudaDeviceGetLimit(&stack, cudaLimitStackSize), "stack query");
        printf("SHARED_REPLAY stack=%zu permutations=%d no_next=true no_visited=true no_commit=true\n", stack, perms);
        check(initializeSemanticRuntime(), "constants");
        std::ofstream out(argv[2]); need(out.good(), "output");
        out << "layer\trepeat\tmode\tindex\tid\tfp\tdigest\tcycles\tevent_ms\tcpu_equal\n";
        int layers = in.count(12), outputs = 0, cpuMismatch = 0;
        for (int layer = 1; layer <= layers; layer++) {
            int words = in.count(); std::vector<long long> heap(words);
            for (auto& w : heap) w = in.word(8);
            int count = in.count(4096), vars = -1;
            std::vector<long long> roots; std::vector<std::string> ids;
            std::vector<unsigned long long> cpu;
            for (int i = 0; i < count; i++) {
                ids.push_back(in.name()); int n = in.count(128);
                need(n > 0 && (vars < 0 || vars == n), "vars"); vars = n;
                for (int v = 0; v < vars; v++) roots.push_back(in.word(8));
                cpu.push_back(in.word(8)); in.word(8);
            }
            need(count > 0 && count <= 512, "sample count");
            int originals = count; auto originalRoots = roots;
            for (int i = count; i < 512; i++) {
                int j = i % originals; ids.push_back(ids[j]); cpu.push_back(cpu[j]);
                roots.insert(roots.end(), originalRoots.begin() + j * vars, originalRoots.begin() + (j + 1) * vars);
            }
            count = 512;
            long long *dh = nullptr, *dr = nullptr; Result* result = nullptr;
            check(cudaMalloc(&dh, heap.size() * 8), "heap");
            check(cudaMalloc(&dr, roots.size() * 8), "roots");
            check(cudaMalloc(&result, count * sizeof(Result)), "results");
            check(cudaMemcpy(dh, heap.data(), heap.size() * 8, cudaMemcpyHostToDevice), "upload");
            check(cudaMemcpy(dr, roots.data(), roots.size() * 8, cudaMemcpyHostToDevice), "upload");
            cudaEvent_t start, end; check(cudaEventCreate(&start), "event"); check(cudaEventCreate(&end), "event");
            std::vector<Result> reference;
            for (int r = 0; r < repeats; r++) for (int slot = 0; slot < 2; slot++) {
                bool shared = ((r & 1) ? 1 - slot : slot) != 0;
                check(cudaEventRecord(start), "start");
                pairedReplay<<<4,128>>>(dh, dr, vars, count, shared, result);
                check(cudaGetLastError(), "launch"); check(cudaEventRecord(end), "end");
                check(cudaEventSynchronize(end), "finish");
                float ms = 0; check(cudaEventElapsedTime(&ms, start, end), "time");
                std::vector<Result> got(count);
                check(cudaMemcpy(got.data(), result, count * sizeof(Result), cudaMemcpyDeviceToHost), "download");
                if (reference.empty()) { need(!shared, "reference first"); reference = got; }
                for (int i = 0; i < count; i++) {
                    need(got[i].valid && reference[i].valid, "semantic failure");
                    need(got[i].fp == reference[i].fp && got[i].digest == reference[i].digest, "pair mismatch");
                    bool equal = got[i].fp == cpu[i]; if (!equal) cpuMismatch++;
                    out << layer << '\t' << r << '\t' << (shared ? "shared" : "reference") << '\t'
                        << i << '\t' << ids[i] << '\t' << std::hex << got[i].fp << '\t' << got[i].digest << std::dec
                        << '\t' << got[i].cycles << '\t' << ms << '\t' << equal << '\n';
                }
                outputs += count;
                printf("SHARED_EVENT layer=%d repeat=%d mode=%s originals=%d count=%d ms=%.6f pair_parity=PASS\n",
                    layer, r, shared ? "shared" : "reference", originals, count, ms);
            }
            check(cudaEventDestroy(start), "event free"); check(cudaEventDestroy(end), "event free");
            check(cudaFree(result), "result free"); check(cudaFree(dr), "roots free"); check(cudaFree(dh), "heap free");
        }
        in.finish(); check(cudaDeviceSynchronize(), "quiesce"); freeSemanticRuntime();
        out.flush(); need(out.good(), "flush");
        printf("SHARED_COMPLETE outputs=%d pair_parity=PASS tlc_fp64_compat=%s mismatches=%d\n",
            outputs, cpuMismatch ? "FAIL" : "PASS", cpuMismatch);
        return cpuMismatch ? 65 : 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "SHARED_ERROR %s\n", e.what()); cudaDeviceReset(); return 1;
    }
}
