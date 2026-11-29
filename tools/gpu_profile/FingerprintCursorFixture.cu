#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif
#include "semantic-fixture.cuh"

struct FingerprintResult { bool valid=false; unsigned long long fp=0, digest=0; Counts counts; };
struct Item {
    int offset=0, tag=0, integer=0, permutation=0, child=0, childPermutation=0;
    unsigned long long string=0;
};
struct OrderResult { bool valid=false; int size=0; Item items[32]; Counts counts; };
#define CURSOR_ADAPTER base_test
#define CURSOR_SEMANTIC baseline
#define CURSOR_CANDIDATE 0
#include "FingerprintCursorAdapter.cuh"
#undef CURSOR_ADAPTER
#undef CURSOR_SEMANTIC
#undef CURSOR_CANDIDATE
#define CURSOR_ADAPTER next_test
#define CURSOR_SEMANTIC candidate
#define CURSOR_CANDIDATE 1
#include "FingerprintCursorAdapter.cuh"
#undef CURSOR_ADAPTER
#undef CURSOR_SEMANTIC
#undef CURSOR_CANDIDATE

static void need(bool valid, const std::string& why) { if (!valid) throw std::runtime_error(why); }
struct Case { std::string name; int root; bool valid; bool order; int depth=0; };
struct Data {
    std::vector<long long> heap;
    std::vector<Case> cases;
    std::mt19937 random{9917};
    int scalar(int tag, unsigned int aux) {
        int offset=heap.size(); heap.push_back(baseline::gpuTlaMakeHeader(tag,0,aux)); return offset;
    }
    int integer(int x) { return scalar(2, x); }
    int model(int x) { int o=scalar(3,0); heap.push_back(x); heap.push_back(0); return o; }
    int string(unsigned long long id) { int o=scalar(9,0); heap.push_back(id); return o; }
    int container(int tag, const std::vector<long long>& payload, int size, int kind=0) {
        int o=heap.size(); heap.push_back(baseline::gpuTlaMakeHeader(tag,size,kind));
        heap.insert(heap.end(),payload.begin(),payload.end()); return o;
    }
    int record(int n, bool shuffle=true) {
        std::vector<int> order; for(int i=0;i<n;++i)order.push_back(i);
        if(shuffle)std::shuffle(order.begin(),order.end(),random);
        std::vector<long long> fields,children;
        for(int i:order){fields.push_back(100+i);children.push_back(integer(1000+i));}
        fields.insert(fields.end(),children.begin(),children.end()); return container(7,fields,n);
    }
    int function(int n, bool shuffle=true) {
        std::vector<int> order; for(int i=0;i<n;++i)order.push_back(i);
        if(shuffle)std::shuffle(order.begin(),order.end(),random);
        std::vector<long long> keys,children;
        for(int i:order){keys.push_back(integer(i-7));children.push_back(integer(1000+i));}
        keys.insert(keys.end(),children.begin(),children.end()); return container(6,keys,n);
    }
    int add(std::string name,int root,bool valid=true,bool order=false,int depth=0) {
        cases.push_back({name,root,valid,order,depth});return root;
    }
    Data() {
        add("record32",record(32),true,true);add("function32",function(32),true,true);
        for(int n:{0,1,2,6,12}) {
            add("record"+std::to_string(n),record(n),true,true);
            add("function"+std::to_string(n),function(n),true,true);
        }
        for(int trial=0;trial<24;++trial) {
            add("shuffle-record-"+std::to_string(trial),record(2+trial%11),true,true);
            add("shuffle-function-"+std::to_string(trial),function(2+trial%11),true,true);
        }
        int one=integer(1),two=integer(2),m0=model(0),m1=model(1);
        int set=add("set-duplicates",container(5,{two,one,one},3));
        int tuple=add("tuple",container(4,{m1,set,one},3),true,true);
        add("empty-tuple",container(4,{},0),true,true);
        add("interval-function",container(6,{-1,0,one,two},2,1),true,true);
        add("empty-interval-function",container(6,{1,0},0,1),true,true);
        add("interval",container(8,{1,4},0));
        add("empty-interval",container(8,{2,1},0));
        int inner=add("inner-record",container(7,{103,101,tuple,m0},2),true,true);
        int f=add("model-key-function",container(6,{m0,m1,inner,set},2),true,true);
        add("nested-record",container(7,{106,102,104,f,inner,tuple},3),true,true);
        add("nested-function-keys",container(6,{inner,record(1),set,tuple},2),true,true);
        add("utf16-string",string(139));
        add("duplicate-keys",container(6,{one,one,tuple,inner},2),false,true);
        add("duplicate-semantic-keys",container(6,{one,integer(1),one,two},2),false,true);
        add("duplicate-fields",container(7,{100,100,one,two},2),false,true);
        add("duplicate-field-tokens",container(7,{138,139,one,two},2),false,true);
        add("missing-field-token",container(7,{100,9999,one,two},2),false,true);
        int bad=scalar(255,0);
        add("comparison-error",container(6,{one,bad,one,two},2),false,true);
        add("child-error",container(7,{100,bad},1),false,true);
        add("function-kind-error",container(6,{one,one},1,9),false,true);
        add("negative-int",integer(-2147483647-1));
        add("depth-error",inner,false,false,129);
        add("nested-boundary-depth-error",inner,false,false,128);
        int deep=one;
        for(int d=0;d<130;++d)deep=container(7,{100,deep},1);
        add("nested-depth-error",deep,false);
    }
};

static unsigned long long ids[40],models[]={100,101},table[256];
static int tokens[40],offsets[41],permutations[]={0,1,1,0},types[]={0,0};
static unsigned short chars[80];
static void registry() {
    for(int i=0;i<40;++i) {
        ids[i]=100+i; tokens[i]=(i*17)%41; offsets[i]=2*i;
        chars[2*i]='A'+i; chars[2*i+1]=i==39?0x4e2d:'a'+i%26;
    }
    tokens[39]=tokens[38];offsets[40]=80;
    unsigned long long powers[72],value=0x8000000000000000ULL;
    for(int i=0;i<72;++i){powers[i]=value;value=(value>>1)^((value&1)?0x911498ae0e66bad6ULL:0ULL);}
    for(int b=0;b<256;++b){table[b]=0;for(int bit=0;bit<8;++bit)if(b&(1<<bit))table[b]^=powers[71-bit];}
}

#ifdef __CUDACC__
static void check(cudaError_t error,const char* label) {
    if(error!=cudaSuccess)throw std::runtime_error(std::string(label)+": "+cudaGetErrorString(error));
}
template<typename T> static T* upload(const T* source,size_t count) {
    T* out;check(cudaMalloc(&out,count*sizeof(T)),"allocate");
    check(cudaMemcpy(out,source,count*sizeof(T),cudaMemcpyHostToDevice),"upload");return out;
}
#define BIND(NS, SYMBOL, DATA, COUNT) do { auto p=upload(DATA,COUNT); check(cudaMemcpyToSymbol(NS::SYMBOL,&p,sizeof(p)),"bind " #SYMBOL); } while(0)
#define SETUP(NS) do { BIND(NS,dSemanticStringIds,ids,40);BIND(NS,dSemanticStringTokens,tokens,40); \
    BIND(NS,dSemanticStringOffsets,offsets,41);BIND(NS,dSemanticStringChars,chars,80); \
    BIND(NS,dSemanticModelStrings,models,2);BIND(NS,dSemanticModelTypes,types,2); \
    BIND(NS,dSemanticPermutationMap,permutations,4); \
    check(cudaMemcpyToSymbol(NS::cSemanticFpTable,table,sizeof(table)),"fp table"); } while(0)
__global__ void configure(int mode) { baseline::dSemanticIdentityMode=mode;candidate::dSemanticIdentityMode=mode; }
__global__ void evaluateKernel(const long long* heap,int root,int perm,int mode,int depth,
        FingerprintResult* result,OrderResult* order,bool ordering) {
    base_test::evaluate(heap,root,perm,mode,depth,result);
    next_test::evaluate(heap,root,perm,mode,depth,result+1);
    if(ordering){base_test::sequence(heap,root,perm,order);next_test::sequence(heap,root,perm,order+1);}
}
__global__ void fingerprintKernel(const long long* heap,int root,int mode,bool next,FingerprintResult* out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(next)next_test::evaluate(heap,root,0,mode,0,out+i);
    else base_test::evaluate(heap,root,0,mode,0,out+i);
}

static int deepProbe(const char* side, const char* stackBytes, const char* modeName) {
    const std::string variant(side);
    const int mode = std::stoi(modeName);
    need(variant == "baseline" || variant == "candidate", "deep probe variant");
    need(mode == 0 || mode == 3, "deep probe mode");
    const size_t requestedStack = std::stoul(stackBytes);
    check(cudaDeviceSetLimit(cudaLimitStackSize, requestedStack), "set probe stack");
    size_t actualStack = 0;
    check(cudaDeviceGetLimit(&actualStack, cudaLimitStackSize), "read probe stack");
    registry();
    Data data;
    SETUP(baseline);
    SETUP(candidate);
    const auto test = std::find_if(data.cases.begin(), data.cases.end(),
            [](const Case& entry) { return entry.name == "nested-depth-error"; });
    need(test != data.cases.end(), "deep probe input");
    auto heap = upload(data.heap.data(), data.heap.size());
    FingerprintResult result;
    FingerprintResult* output;
    check(cudaMalloc(&output, sizeof(result)), "probe output");
    printf("DEEP_PROBE side=%s mode=%d requested_stack=%zu actual_stack=%zu\n",
            side, mode, requestedStack, actualStack);
    fflush(stdout);
    configure<<<1,1>>>(mode == 3 ? 2 : 0);
    fingerprintKernel<<<1,1>>>(heap, test->root, mode, variant == "candidate", output);
    check(cudaGetLastError(), "launch deep probe");
    check(cudaDeviceSynchronize(), "finish deep probe");
    check(cudaMemcpy(&result, output, sizeof(result), cudaMemcpyDeviceToHost), "read deep result");
    need(!result.valid, "deep value should be rejected");
    puts("DEEP_PROBE_PASS rejected_at_depth_guard=true");
    check(cudaFree(output), "free deep result");
    check(cudaFree(heap), "free deep heap");
    check(cudaDeviceReset(), "cleanup deep registry");
    return 0;
}
#else
#define SETUP(NS) do { NS::dSemanticStringIds=ids;NS::dSemanticStringTokens=tokens; \
    NS::dSemanticStringOffsets=offsets;NS::dSemanticStringChars=chars; \
    NS::dSemanticModelStrings=models;NS::dSemanticModelTypes=types; \
    NS::dSemanticPermutationMap=permutations;std::copy(table,table+256,NS::cSemanticFpTable); } while(0)
#endif

static void same(const FingerprintResult& a,const FingerprintResult& b,const std::string& label) {
    need(a.valid==b.valid,"status "+label);
    if(a.valid)need(a.fp==b.fp&&a.digest==b.digest,"fingerprints "+label);
}
static void same(const OrderResult& a,const OrderResult& b,const std::string& label) {
    need(a.valid==b.valid&&a.size==b.size,"order status "+label);
    for(int i=0;i<a.size;++i){const auto& x=a.items[i];const auto& y=b.items[i];
        need(x.offset==y.offset&&x.tag==y.tag&&x.integer==y.integer&&x.permutation==y.permutation
            &&x.child==y.child&&x.childPermutation==y.childPermutation&&x.string==y.string,"order "+label);}
}
int main(int argc, char** argv) {
    try {
#ifdef __CUDACC__
        if (argc == 5 && std::string(argv[1]) == "--deep") {
            return deepProbe(argv[2], argv[3], argv[4]);
        }
#endif
        const bool validateOnly = argc == 2 && std::string(argv[1]) == "--validate-only";
        need(argc == 1 || validateOnly, "usage: fixture [--validate-only | --deep SIDE STACK MODE]");
        registry();Data data;SETUP(baseline);SETUP(candidate);
        const long long* heap=data.heap.data();
        FingerprintResult results[2];OrderResult orders[2];
#ifdef __CUDACC__
        heap=upload(heap,data.heap.size());
        auto dr=upload(results,2);auto dorder=upload(orders,2);
        check(cudaDeviceSetLimit(cudaLimitStackSize,98304),"stack");
#endif
        int comparisons=0,sequences=0;
        for(const auto& test:data.cases) {
#ifdef __CUDACC__
            if(test.name=="nested-depth-error") {
                printf("NOT_RUN name=nested-depth-error reason=130_recursive_frames_exceed_fixed_device_stack host_test_retained=true\n");
                continue;
            }
#endif
            for(int mode=0;mode<6;++mode)for(int perm=0;perm<2;++perm) {
            const std::string label=test.name+"/mode"+std::to_string(mode)+"/perm"+std::to_string(perm);
            const bool ordering=test.order&&mode==0;
#ifdef __CUDACC__
            configure<<<1,1>>>(mode==3?2:0);
            evaluateKernel<<<1,1>>>(heap,test.root,perm,mode,test.depth,dr,dorder,ordering);
            check(cudaGetLastError(),"launch");
            check(cudaMemcpy(results,dr,sizeof(results),cudaMemcpyDeviceToHost),"results");
            if(ordering)check(cudaMemcpy(orders,dorder,sizeof(orders),cudaMemcpyDeviceToHost),"orders");
#else
            baseline::dSemanticIdentityMode=candidate::dSemanticIdentityMode=mode==3?2:0;
            base_test::evaluate(heap,test.root,perm,mode,test.depth,results);
            next_test::evaluate(heap,test.root,perm,mode,test.depth,results+1);
            if(ordering){base_test::sequence(heap,test.root,perm,orders);next_test::sequence(heap,test.root,perm,orders+1);}
#endif
            same(results[0],results[1],label);++comparisons;
            if(mode<4)need(results[0].valid==test.valid,"expected acceptance "+label);
            if(ordering){same(orders[0],orders[1],label);++sequences;}
            printf("VALUE name=%s mode=%d perm=%d valid=%d fp=%016llx digest=%016llx parity=PASS\n",
                test.name.c_str(),mode,perm,results[0].valid,results[0].fp,results[0].digest);
            if(ordering&&perm==0&&(test.name=="record32"||test.name=="function32")) {
                for(int side=0;side<2;++side)printf("SCAN name=%s side=%s slots=%llu compares=%llu tokens=%llu\n",
                    test.name.c_str(),side?"cursor":"baseline",orders[side].counts.slots,orders[side].counts.compares,orders[side].counts.tokens);
#if CURSOR_COUNTS
                need(orders[0].counts.slots==16896&&orders[1].counts.slots==1024,"32-entry scan counts");
#endif
            }
            if(perm==0&&(mode==0||mode==3)&&(test.name=="record32"||test.name=="function32")) {
                for(int side=0;side<2;++side)printf("WALK_SCAN name=%s mode=%d side=%s slots=%llu compares=%llu tokens=%llu\n",
                    test.name.c_str(),mode,side?"cursor":"baseline",results[side].counts.slots,
                    results[side].counts.compares,results[side].counts.tokens);
#if CURSOR_COUNTS
                need(results[0].counts.slots==16896&&results[1].counts.slots==1024,"integrated fingerprint scan counts");
#endif
            }
        }
        }
#if defined(__CUDACC__) && !CURSOR_COUNTS
        if (!validateOnly) {
        check(cudaFree(dr),"free");
        check(cudaMalloc(&dr,128*sizeof(FingerprintResult)),"timing results");
        cudaEvent_t begin,end;check(cudaEventCreate(&begin),"event");check(cudaEventCreate(&end),"event");
        for(int root:{data.cases[0].root,data.cases[1].root})for(int mode:{0,3}) {
            configure<<<1,1>>>(mode==3?2:0);
            for(bool next:{false,true})fingerprintKernel<<<1,128>>>(heap,root,mode,next,dr);
            check(cudaDeviceSynchronize(),"warmup");
            for(int pair=0;pair<3;++pair)for(int side=0;side<2;++side) {
                bool next=((pair&1)?1-side:side)!=0;
                check(cudaEventRecord(begin),"begin");
                for(int repeat=0;repeat<8;++repeat)fingerprintKernel<<<1,128>>>(heap,root,mode,next,dr);
                check(cudaEventRecord(end),"end");check(cudaEventSynchronize(end),"finish");
                float ms;check(cudaEventElapsedTime(&ms,begin,end),"event elapsed");
                printf("FP_EVENT root=%s mode=%d pair=%d side=%s repeats=8 lanes=128 ms=%.6f\n",
                    root==data.cases[0].root?"record32":"function32",mode,pair,next?"cursor":"baseline",ms);
            }
        }
        check(cudaEventDestroy(begin),"event free");check(cudaEventDestroy(end),"event free");
        }
#endif
        printf("CURSOR_PASS cases=%zu value_comparisons=%d order_comparisons=%d counters=%d\n",data.cases.size(),comparisons,sequences,CURSOR_COUNTS);
#ifdef __CUDACC__
        check(cudaFree(dr),"free results");check(cudaFree(dorder),"free orders");
        check(cudaFree((void*)heap),"free heap");check(cudaDeviceReset(),"cleanup registry");
#endif
        return 0;
    } catch(const std::exception& error) { fprintf(stderr,"CURSOR_FAIL %s\n",error.what());return 1; }
}
