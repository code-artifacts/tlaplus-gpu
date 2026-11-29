#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <initializer_list>
#include "FocusedFusedProfile.cuh"

using namespace focused_profile;

__global__ void componentFixture(int sources, int base) {
    const int index = blockIdx.x*blockDim.x+threadIdx.x;
    if (index >= sources) return;
    Source source(base+index);
    add(CANDIDATES);
    { Scope identity(IDENTITY); add(ID_CALLS); node(1, 0); }
    { Scope checks(CHECKS); instruction(); allocation(3); }
    { Visit visited(true); visited.observe(0); visited.finish(0, 1, true); }
}

static void check(cudaError_t e, const char* where) {
    if (e != cudaSuccess) {
        fprintf(stderr,"COMPONENT_FAIL %s %s\n",where,cudaGetErrorString(e));
        release(); exit(1);
    }
}
static void require(bool value, const char* where) {
    if (!value) { fprintf(stderr,"COMPONENT_ASSERT %s\n",where); release(); exit(1); }
}

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    setenv("TLC_QUALIFIED_PROFILE",argv[1],1);
    setenv("TLC_FOCUSED_PROFILE_PHASE",argv[2],1);
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"stream");
    check(initialize(),"init");
    const int selectedMode = host.mode;
    require(host.initialized,"init flag");
    require((host.mode==0) == (host.device==nullptr && host.pinned==nullptr),"off allocation");
    if (host.mode) {
        cudaPointerAttributes pointer{};
        check(cudaPointerGetAttributes(&pointer,host.pinned),"pinned attributes");
        require(pointer.type == cudaMemoryTypeHost,"pinned type");
        require(reset(stream,0)==cudaErrorInvalidValue,"reject zero");
        require(reset(stream,SLOTS*128+1)==cudaErrorInvalidValue,"reject overflow");
    }
    int depth=0;
    for (int sources : {32768,129,1}) {
        check(reset(stream,sources),"reset");
        if (host.mode) require(reset(stream,sources)==cudaErrorInvalidValue,"reject pending reuse");
        for (int base=0; base<sources; base+=16384) {
            const int count = sources-base < 16384 ? sources-base : 16384;
            componentFixture<<<(count+127)/128,128,0,stream>>>(count,base);
        }
        check(cudaGetLastError(),"fixture");
        check(enqueue(stream),"enqueue");
        // This is the fixture's original completion fence, not an added observer fence.
        check(cudaStreamSynchronize(stream),"original fence");
        check(emit(++depth,0,sources),"emit");
        if (host.mode) {
            for (int i=0; i<host.slots; ++i) {
                const Context& c=host.pinned[i]; if (!c.complete) continue;
                require(c.count[CANDIDATES]==1 && c.count[ID_CALLS]==1 && c.count[NEW_IDS]==1,"counts");
                require(c.ir[CHECKS]==1 && c.allocWords[CHECKS]==3,"owner classification");
                unsigned long long ticks=0;for(int o=0;o<OWNERS;++o)ticks+=c.ticks[o];
                require((host.mode==1 && ticks==0) || (host.mode==2 && ticks>0),"count/cycles isolation");
            }
            require(!host.pending,"host buffer reusable only after fence/emit");
        }
    }
    check(release(),"release");check(release(),"idempotent release");
    setenv("TLC_QUALIFIED_PROFILE","invalid",1);
    require(initialize()==cudaErrorInvalidValue,"reject mode");
    check(release(),"invalid-mode cleanup");
    setenv("TLC_QUALIFIED_PROFILE","count",1);
    setenv("TLC_FOCUSED_PROFILE_PHASE","128",1);
    require(initialize()==cudaErrorInvalidValue,"reject phase");
    check(release(),"invalid-phase cleanup");
    check(cudaStreamDestroy(stream),"destroy");
    printf("QUALIFIED_COMPONENT_PASS mode=%d phase=%s descriptors=3 source_split=16384 pinned_checked=true scope=COMPONENT_ONLY\n",
            selectedMode,argv[2]);
}
