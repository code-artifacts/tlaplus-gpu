// Host API contract tests only. Fake CUDA timestamps are NOT GPU measurements.
#include <cassert>
#include <algorithm>
#include <string>
#include <vector>
#include <limits>
#include "RecursiveLaunchPolicy.h"
struct FakeEvent { bool ready; float stamp; };
using cudaEvent_t = FakeEvent*;
using cudaStream_t = int;
using cudaError_t = int;
const int cudaSuccess = 0;
static int failCreate = 0, creations = 0, records = 0;
static float ticks = 0;
static std::vector<cudaEvent_t> live;
cudaError_t cudaEventCreate(cudaEvent_t* e) {
    if (failCreate) return 2;
    *e = new FakeEvent{false, 0}; live.push_back(*e); ++creations; return 0;
}
cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t) {
    e->ready = false; e->stamp = ticks++; ++records; return 0;
}
cudaError_t cudaEventQuery(cudaEvent_t e) { return e->ready ? 0 : 34; }
cudaError_t cudaEventElapsedTime(float* v, cudaEvent_t a, cudaEvent_t b) {
    if (!a->ready || !b->ready) return 34;
    *v = b->stamp - a->stamp; return 0;
}
cudaError_t cudaEventDestroy(cudaEvent_t e) {
    live.erase(std::find(live.begin(), live.end(), e)); delete e; return 0;
}
void existingFence() { for (auto e : live) e->ready = true; }
#include "SegmentTimeline.h"

int main(int argc, char** argv) {
    assert(argc == 2);
    std::string mode(argv[1]);
    int lanes = 0;
    assert(recursive_launch::lanes(nullptr, &lanes) && lanes == 1024);
    for (auto text : {"8", "16", "32", "64"}) {
        assert(recursive_launch::lanes(text, &lanes));
        for (int n : {1, 127, 128, 129, 1023, 1024, 1025, 8192, 530587, INT_MAX}) {
            int launched = 0;
            assert(recursive_launch::launchLanes(n, 65536, lanes, &launched));
            assert(launched <= lanes && launched % 128 == 0);
            // Same one-source-per-lane mapping and disjoint source ranges as
            // genericResidentStepKernel; no grid-stride or state skipping.
            if (n < 1000000) {
                int seen = 0;
                for (int base = 0; base < n;) {
                    const int count = std::min(n - base, std::min(65536, lanes));
                    for (int lane = 0; lane < count; ++lane) {
                        assert(lane < launched); assert(base + lane == seen++);
                    }
                    base += count;
                }
                assert(seen == n);
            }
        }
    }
    for (auto text : {"", "0", "7", "9", "128", "-8", "+8", "08", "8x", "8 ", "2147483647"})
        assert(!recursive_launch::lanes(text, &lanes));
    std::size_t bytes = 0;
    assert(recursive_launch::bytes(8192, 54536, &bytes) && bytes == 446758912);
    assert(!recursive_launch::bytes(8192, SIZE_MAX, &bytes));
    assert(!recursive_launch::bytes(0, 54536, &bytes));
    assert(!recursive_launch::bytes(SIZE_MAX, 54536, &bytes));
    assert(!recursive_launch::bytes(1, 0, &bytes));
    assert(!recursive_launch::launchLanes(0, 65536, 1024, &lanes));
    setenv("TLC_GPU_TIMELINE", mode == "disabled" ? "0" : "1", 1);
    {
        segment_timeline::Descriptor descriptor(1, 0, 1);
        if (mode == "allocation-failure") failCreate = 1;
        segment_timeline::Record record("compaction", "accepted", 1, 0, 1, 1024, 1024, 1);
        if (mode != "incomplete") {
            record.beginStage(0); record.endStage(0);
            record.stop();
            if (mode != "missing-fence") existingFence();
            record.emit(0, 100);
            descriptor.complete = true;
        }
    }
    assert(live.empty());
    if (mode == "disabled") assert(creations == 0 && records == 0);
    std::printf("HOST_CONTRACT_OK mode=%s events_created=%d (fake CUDA; no GPU execution)\n", mode.c_str(), creations);
}
