// Reuse the bounded parser and checked CUDA helpers. The original TLC oracle
// remains a separate unchanged test; this experiment reports its mismatches.
#define main originalCanonicalOracleMain
#include "base-replay.cu"
#undef main

__global__ void factorReplay(const long long* heap, const long long* roots,
        int vars, int count, bool pair, ReplayResult* output) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    unsigned long long fp = 0, digest = 0, start = clock64();
    bool valid = semanticCanonicalFingerprint(heap, roots + (size_t)i * vars,
            vars, &fp, pair ? &digest : nullptr);
    output[i] = {fp, digest, clock64() - start, valid};
}

int main(int argc, char** argv) {
    try {
        need(argc == 4, "fixture output-tsv observation=0|1");
        bool observe = std::stoi(argv[3]) != 0;
        Input in(argv[1]); need(in.word(4) == 0x53594d31, "fixture magic");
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
        int permutations = in.count(65536);
        need(permutations > 0, "nonempty permutation table");
        for (int i = 0; i < permutations * gSemanticPendingModelCount; i++)
            gSemanticPendingPermutations.push_back(in.count());
        gSemanticPendingEnabled = true; gSemanticPendingPermutationCount = permutations;
        gSemanticPendingPageShift = 12; gGenericHashCapacity = 4096;
        check(cudaSetDevice(0), "device");
        check(cudaDeviceSetLimit(cudaLimitStackSize, 98304), "stack");
        size_t stack = 0; check(cudaDeviceGetLimit(&stack, cudaLimitStackSize), "effective stack");
        cudaDeviceProp prop; check(cudaGetDeviceProperties(&prop, 0), "properties");
        printf("FACTOR_DEVICE %s cc=%d.%d stack=%zu observation=%d permutations=%d\n",
                prop.name, prop.major, prop.minor, stack, observe, permutations);
        printf("COST_ISOLATION_ONLY no_next=true no_visited=true no_commit=true identity_unchanged=true\n");
        check(initializeSemanticRuntime(), "semantic constants");
        std::ofstream out(argv[2]); need(out.good(), "output");
        out << "depth\trepeat\tmode\tindex\tid\tfp\tdigest\tcpu_fp\tcpu_equal\tcycles\tcompare_calls\tselection_compares\tfp_compares\tdigest_compares\tcompare_depth\tselection_cycles\tfp_cycles\tdigest_cycles\tevent_ms\n";
        int layers = in.count(12), outputs = 0, mismatches = 0;
        for (int layer = 1; layer <= layers; layer++) {
            int words = in.count(); std::vector<long long> heap(words);
            for (auto& w : heap) w = (long long)in.word(8);
            int count = in.count(512), vars = -1;
            std::vector<long long> roots;
            std::vector<std::string> ids;
            std::vector<unsigned long long> cpu;
            for (int i = 0; i < count; i++) {
                ids.push_back(in.name()); int n = in.count(128);
                need(n > 0 && (vars < 0 || n == vars), "variable count"); vars = n;
                for (int v = 0; v < vars; v++) roots.push_back((long long)in.word(8));
                cpu.push_back(in.word(8)); in.word(8); // Identity-only CPU FP is not used.
            }
            need(count > 0, "empty group");
            int original = count; auto originalRoots = roots;
            for (int i = count; i < 512; i++) {
                int j = i % original;
                ids.push_back(ids[j]); cpu.push_back(cpu[j]);
                roots.insert(roots.end(), originalRoots.begin() + j * vars,
                        originalRoots.begin() + (j + 1) * vars);
            }
            count = 512;
            printf("FACTOR_GRID depth=%d originals=%d count=512 threads=128 blocks=4\n", layer, original);
            long long *dh = nullptr, *dr = nullptr;
            ReplayResult* result = nullptr; SymReplayStats* stats = nullptr;
            check(cudaMalloc(&dh, heap.size() * 8), "heap");
            check(cudaMalloc(&dr, roots.size() * 8), "roots");
            check(cudaMalloc(&result, count * sizeof(ReplayResult)), "results");
            check(cudaMalloc(&stats, count * sizeof(SymReplayStats)), "stats");
            check(cudaMemcpy(dh, heap.data(), heap.size() * 8, cudaMemcpyHostToDevice), "upload heap");
            check(cudaMemcpy(dr, roots.data(), roots.size() * 8, cudaMemcpyHostToDevice), "upload roots");
            SymReplayStats* active = observe ? stats : nullptr;
            check(cudaMemcpyToSymbol(symReplayStats, &active, sizeof(active)), "observe");
            cudaEvent_t start, end;
            check(cudaEventCreate(&start), "start event"); check(cudaEventCreate(&end), "end event");
            std::vector<ReplayResult> reference;
            // First pair is AB so every later FP-only/repeated output has a
            // complete native pair reference. All measured pairs are retained.
            for (int repeat = 0; repeat < 4; repeat++) for (int slot = 0; slot < 2; slot++) {
                bool pair = ((repeat & 1) ? 1 - slot : slot) == 0;
                check(cudaMemset(stats, 0, count * sizeof(SymReplayStats)), "clear stats");
                check(cudaEventRecord(start), "start");
                factorReplay<<<4,128>>>(dh, dr, vars, count, pair, result);
                check(cudaGetLastError(), "launch"); check(cudaEventRecord(end), "end");
                check(cudaEventSynchronize(end), "finish");
                float ms = 0; check(cudaEventElapsedTime(&ms, start, end), "elapsed");
                std::vector<ReplayResult> got(count); std::vector<SymReplayStats> observed(count);
                check(cudaMemcpy(got.data(), result, count * sizeof(ReplayResult), cudaMemcpyDeviceToHost), "results");
                check(cudaMemcpy(observed.data(), stats, count * sizeof(SymReplayStats), cudaMemcpyDeviceToHost), "counters");
                if (reference.empty()) { need(pair, "reference order"); reference = got; }
                for (int i = 0; i < count; i++) {
                    need(got[i].valid && reference[i].valid, "native semantic error");
                    need(got[i].fp == reference[i].fp, "native FP parity");
                    need(!pair || got[i].digest == reference[i].digest, "native digest repeat parity");
                    bool cpuEqual = got[i].fp == cpu[i];
                    if (!cpuEqual) mismatches++;
                    auto s = observed[i];
                    out << layer << '\t' << repeat << '\t' << (pair ? "pair" : "fp_only") << '\t'
                        << i << '\t' << ids[i] << '\t' << std::hex << got[i].fp << '\t' << got[i].digest
                        << '\t' << cpu[i] << std::dec << '\t' << cpuEqual << '\t' << got[i].cycles
                        << '\t' << s.compares << '\t' << s.selectionCompares << '\t' << s.fpCompares
                        << '\t' << s.digestCompares << '\t' << s.maxDepth << '\t' << s.selectionCycles
                        << '\t' << s.fpCycles << '\t' << s.digestCycles << '\t' << ms << '\n';
                }
                outputs += count;
                printf("FACTOR_EVENT depth=%d repeat=%d mode=%s event_ms=%.6f\n",
                        layer, repeat, pair ? "pair" : "fp_only", ms);
            }
            active = nullptr; check(cudaMemcpyToSymbol(symReplayStats, &active, sizeof(active)), "detach");
            check(cudaEventDestroy(start), "destroy start"); check(cudaEventDestroy(end), "destroy end");
            check(cudaFree(stats), "free stats"); check(cudaFree(result), "free results");
            check(cudaFree(dr), "free roots"); check(cudaFree(dh), "free heap");
        }
        in.finish(); check(cudaDeviceSynchronize(), "quiesce"); freeSemanticRuntime();
        out.flush(); need(out.good(), "flush");
        printf("FACTOR_COMPLETE outputs=%d native_repeat_parity=PASS tlc_fp64_compat=%s mismatches=%d no_bfs=true\n",
                outputs, mismatches ? "FAIL" : "PASS", mismatches);
        // A complete diagnostic with incompatible TLC FP64 is not a passing
        // correctness experiment. Keep a distinct, documented failure exit.
        return mismatches ? 65 : 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "FACTOR_ERROR %s\n", e.what());
        cudaDeviceReset();
        return 1;
    }
}
