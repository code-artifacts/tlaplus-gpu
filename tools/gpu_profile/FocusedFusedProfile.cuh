#ifndef TLC_FOCUSED_FUSED_PROFILE_H
#define TLC_FOCUSED_FUSED_PROFILE_H
// Included only by an isolated source snapshot. Each selected lane owns its block context.
namespace focused_profile {
enum Owner { REMAINDER, IDENTITY, VISITED, CHECKS, OWNERS };
enum Metric {
    SOURCES, CANDIDATES, BRANCHES, ID_CALLS, PAIR_NODES, COMPARES,
    SET_SCANS, CARD_ELEMENTS, CARD_PRIORS, FCN_RANKS, FCN_SCANS, RECORD_RANKS,
    RECORD_SCANS, ALLOC_CALLS, ALLOC_WORDS, FIND_CALLS, INSERT_CALLS,
    ITERATIONS, RESERVED, ADVANCES, NEW_IDS, EXISTING, MISSES, MAX_PROBE,
    MAX_RETRIES, FP_UPDATES, DIGEST_UPDATES, METRICS
};
const int SLOTS = 512, BINS = 16, TAGS = 16, DEPTHS = 10;
struct Context {
    unsigned long long count[METRICS], ticks[OWNERS], ir[OWNERS], allocWords[OWNERS];
    unsigned long long tags[TAGS], depths[DEPTHS], probes[BINS], retries[BINS];
    unsigned long long comparesByOwner[OWNERS], scansByOwner[OWNERS];
    unsigned long long last;
    int owner, active, source, complete;
};
__device__ bool enabled;
__device__ int phase;
__device__ Context* records;
__device__ bool activeBlocks[SLOTS];
__device__ __forceinline__ Context& context() { __shared__ Context value; return value; }
__device__ __forceinline__ bool selected() { return enabled && (int)threadIdx.x == phase; }
__device__ __forceinline__ bool active() { return selected() && blockIdx.x < SLOTS && activeBlocks[blockIdx.x]; }
__device__ __noinline__ void add(int metric, unsigned long long amount = 1) {
    if (active()) {
        Context& c=context(); c.count[metric] += amount;
        if(metric==COMPARES)c.comparesByOwner[c.owner]+=amount;
        if(metric>=SET_SCANS && metric<=RECORD_SCANS)c.scansByOwner[c.owner]+=amount;
    }
}
__device__ __noinline__ void instruction() { if (active()) ++context().ir[context().owner]; }
__device__ __noinline__ void allocation(int words) {
    if (active()) {
        Context& c = context(); ++c.count[ALLOC_CALLS];
        if (words > 0) { c.count[ALLOC_WORDS] += words; c.allocWords[c.owner] += words; }
    }
}
__device__ __noinline__ void node(int tag, int depth) {
    if (active()) {
        Context& c = context(); ++c.count[PAIR_NODES];
        if (tag >= 0 && tag < TAGS) ++c.tags[tag];
        ++c.depths[depth < 0 ? 0 : depth < DEPTHS ? depth : DEPTHS - 1];
    }
}
__device__ __forceinline__ int bin(unsigned long long n) {
    int b = 0; while (n > 1 && b < BINS - 1) { n >>= 1; ++b; } return b;
}
struct Scope {
    int old; bool on;
    __device__ Scope(int owner):old(0),on(active()) {
        if (on) { Context& c=context(); auto now=clock64();
            c.ticks[c.owner] += now-c.last; old=c.owner; c.owner=owner; c.last=now; }
    }
    __device__ ~Scope() {
        if (on) { Context& c=context(); auto now=clock64();
            c.ticks[c.owner] += now-c.last; c.owner=old; c.last=now; }
    }
};
struct Source {
    bool on; int slot;
    __device__ Source(int ordinal):on(selected()),slot(ordinal / 128) {
        if (on) { Context& c=context(); c=Context{}; c.owner=REMAINDER;
            c.source=ordinal; c.active=1; c.count[SOURCES]=1; c.last=clock64();
            activeBlocks[blockIdx.x]=true; }
    }
    __device__ ~Source() {
        if (on) { Context& c=context(); c.ticks[c.owner]+=clock64()-c.last;
            c.active=0; c.complete=1; if (slot<SLOTS) records[slot]=c;
            activeBlocks[blockIdx.x]=false; }
    }
};
struct Visit {
    Scope scope;
    unsigned long long iterations, reserved;
    bool on;
    __device__ Visit(bool insert):scope(VISITED),iterations(0),reserved(0),on(active()) {
        if(on) add(insert ? INSERT_CALLS : FIND_CALLS);
    }
    // Called after the original branch, including successful publication.
    __device__ void observe(int id) { if(on) { ++iterations; if(id<0) ++reserved; } }
    __device__ void finish(int probe, int result, bool inserted) {
        if(!on)return;
        Context& c=context(); c.count[ITERATIONS]+=iterations; c.count[RESERVED]+=reserved;
        c.count[ADVANCES]+=probe;
        if((unsigned long long)probe>c.count[MAX_PROBE])c.count[MAX_PROBE]=probe;
        if(reserved>c.count[MAX_RETRIES])c.count[MAX_RETRIES]=reserved;
        if(inserted)++c.count[NEW_IDS]; else if(result>0)++c.count[EXISTING]; else ++c.count[MISSES];
        ++c.probes[bin(iterations-reserved)]; ++c.retries[bin(reserved)];
    }
};
inline bool on() {
    const char* v=getenv("TLC_FOCUSED_PROFILE"); return v && strcmp(v,"1")==0;
}
static Context* hostRecords=nullptr;
inline void release() { if(hostRecords)cudaFree(hostRecords); hostRecords=nullptr; }
inline cudaError_t reset(cudaStream_t stream) {
    Context*& device=hostRecords;
    bool value=on(); int p=0;
    const char* input=getenv("TLC_FOCUSED_PROFILE_PHASE");
    if(input) { char* end=nullptr; long n=strtol(input,&end,10);
        if(!*input || *end || n<0 || n>=128)return cudaErrorInvalidValue; p=(int)n; }
    cudaError_t err=cudaSuccess;
    if(value && !device)err=cudaMalloc(&device,sizeof(Context)*SLOTS);
    if(err==cudaSuccess)err=cudaMemcpyToSymbolAsync(enabled,&value,sizeof(value),0,cudaMemcpyHostToDevice,stream);
    if(!value || err!=cudaSuccess)return err;
    err=cudaMemcpyToSymbolAsync(phase,&p,sizeof(p),0,cudaMemcpyHostToDevice,stream);
    if(err==cudaSuccess)err=cudaMemcpyToSymbolAsync(records,&device,sizeof(device),0,cudaMemcpyHostToDevice,stream);
    if(err==cudaSuccess)err=cudaMemsetAsync(device,0,sizeof(Context)*SLOTS,stream);
    return err;
}
inline void array(const unsigned long long* values,int n) {
    fprintf(stderr,"["); for(int i=0;i<n;++i)fprintf(stderr,"%s%llu",i?",":"",values[i]); fprintf(stderr,"]");
}
inline cudaError_t emit(int depth,int base,int sources) {
    if(!on())return cudaSuccess;
    Context* device=nullptr;
    cudaError_t err=cudaMemcpyFromSymbol(&device,records,sizeof(device));
    std::vector<Context> values(SLOTS);
    if(err==cudaSuccess)err=cudaMemcpy(values.data(),device,sizeof(Context)*SLOTS,cudaMemcpyDeviceToHost);
    if(err!=cudaSuccess)return err;
    fprintf(stderr,"FOCUSED_PROFILE {\"schema\":1,\"depth\":%d,\"source_base\":%d,\"sources\":%d,\"record_bytes\":%zu,\"samples\":[",depth,base,sources,sizeof(Context)*SLOTS);
    bool comma=false;
    for(const auto& c:values)if(c.complete) {
        fprintf(stderr,"%s{\"source\":%d,\"counts\":",comma?",":"",c.source);comma=true;
        array(c.count,METRICS);fprintf(stderr,",\"exclusive_owner_cycles\":");array(c.ticks,OWNERS);
        fprintf(stderr,",\"ir_by_owner\":");array(c.ir,OWNERS);
        fprintf(stderr,",\"allocation_words_by_owner\":");array(c.allocWords,OWNERS);
        fprintf(stderr,",\"compares_by_owner\":");array(c.comparesByOwner,OWNERS);
        fprintf(stderr,",\"scans_by_owner\":");array(c.scansByOwner,OWNERS);
        fprintf(stderr,",\"tags\":");array(c.tags,TAGS);fprintf(stderr,",\"depths\":");array(c.depths,DEPTHS);
        fprintf(stderr,",\"probe_log2_hist\":");array(c.probes,BINS);
        fprintf(stderr,",\"retry_log2_hist\":");array(c.retries,BINS);fprintf(stderr,"}");
    }
    fprintf(stderr,"]}\n");return cudaSuccess;
}
}
#endif
