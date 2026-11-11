#include <climits>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define __device__
#define __host__
#define __forceinline__ inline
#include "semantic_tags.inc"
#include "semantic_headers.inc"
int gpuTlaSignedAux(long long value) { return (int)gpuTlaAux(value); }
static bool dSemanticEnabled = true;
static int dSemanticStringCount = 3, dSemanticModelCount = 2, dSemanticPermutationCount = 2;
static unsigned long long dSemanticFpPolynomial = 0x911498ae0e66bad6ULL;
static unsigned long long dSemanticStringIds[] = {10,20,30};
static int dSemanticStringTokens[] = {1,2,3}, dSemanticStringOffsets[] = {0,2,4,7};
static unsigned short dSemanticStringChars[] = {'a','b','m','v',0x0000,0x4e2d,0xffff};
static unsigned long long dSemanticModelStrings[] = {10,20};
static int dSemanticModelTypes[] = {0,0}, dSemanticPermutationMap[] = {0,1,1,0};
static unsigned long long cSemanticFpTable[256];
#include "semantic_body.inc"

static void need(bool ok) { if (!ok) { std::fputs("shared host mismatch\n",stderr);std::exit(1); } }
static int add(std::vector<long long>& heap,int tag,int count,unsigned aux,
        std::initializer_list<long long> payload={}) {
    int root=heap.size();heap.push_back(gpuTlaMakeHeader(tag,count,aux));
    heap.insert(heap.end(),payload.begin(),payload.end());return root;
}
int main() {
    // A deterministic table suffices for exact two-stream preservation, not TLC compatibility.
    for (int i=0;i<256;i++) cSemanticFpTable[i]=0x9e3779b97f4a7c15ULL*(i+1);
    std::vector<long long> heap;std::vector<int> roots;
    int low=add(heap,GPU_TLA_TAG_INT,0,(unsigned)INT_MIN);
    int high=add(heap,GPU_TLA_TAG_INT,0,(unsigned)INT_MAX);
    int zero=add(heap,GPU_TLA_TAG_INT,0,0);
    int ascii=add(heap,GPU_TLA_TAG_STRING,0,0,{10});
    int unicode=add(heap,GPU_TLA_TAG_STRING,0,0,{30});
    int model=add(heap,GPU_TLA_TAG_MODEL,0,0,{0,0});
    int set=add(heap,GPU_TLA_TAG_SET_ENUM,4,0,{high,low,zero,high});
    int tuple=add(heap,GPU_TLA_TAG_TUPLE,3,0,{model,unicode,set});
    int record=add(heap,GPU_TLA_TAG_RECORD,2,0,{30,10,tuple,ascii});
    int function=add(heap,GPU_TLA_TAG_FCN_RCD,2,0,{high,low,record,tuple});
    int interval=add(heap,GPU_TLA_TAG_INTERVAL,0,0,{-1,1});
    int intervalFcn=add(heap,GPU_TLA_TAG_FCN_RCD,2,1,{1,2,ascii,unicode});
    int emptySet=add(heap,GPU_TLA_TAG_SET_ENUM,0,0);
    int emptyTuple=add(heap,GPU_TLA_TAG_TUPLE,0,0);
    int boolean=add(heap,GPU_TLA_TAG_BOOL,0,1);
    int invalid=add(heap,GPU_TLA_TAG_OPAQUE,0,0,{0});
    int missing=add(heap,GPU_TLA_TAG_STRING,0,0,{99});
    roots={low,high,zero,ascii,unicode,model,set,tuple,record,function,interval,
           intervalFcn,emptySet,emptyTuple,boolean,invalid,missing};
    int deep=zero;
    for(int i=1;i<=129;i++){deep=add(heap,GPU_TLA_TAG_TUPLE,1,0,{deep});if(i==16||i==64||i==128||i==129)roots.push_back(deep);}
    int tested=0,failures=0;
    for(int p=0;p<2;p++) for(int root:roots) for(int depth:{0,127,128,129}) {
        GpuSemanticRef value=semanticHeapRef(heap.data(),root,p);
        unsigned long long fp=0x123456789abcdef0ULL,digest=0xcbf29ce484222325ULL;
        bool a=semanticValueFingerprint(value,fp,depth,&fp);
        bool b=semanticValueFingerprint(value,digest,depth,&digest,true);
        GpuSemanticFingerprintPair pair={0x123456789abcdef0ULL,0xcbf29ce484222325ULL};
        bool c=semanticValueFingerprintPair(value,&pair,depth);
        need(c==(a&&b));if(c)need(fp==pair.fp&&digest==pair.digest);else failures++;
        tested++;
    }
    std::printf("SHARED_HOST_PASS cases=%d rejected=%d unicode=true depth_limit_preserved=true TLC_oracle=false\n",tested,failures);
}
