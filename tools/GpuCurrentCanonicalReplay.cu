// SYMMETRY_SOURCE is a count-checked isolated copy of the production translation unit.
#include SYMMETRY_SOURCE
#include <fstream>
#include <stdexcept>
#include <climits>
#include <map>

static void need(bool ok, const char* why) { if (!ok) throw std::runtime_error(why); }
static void check(cudaError_t code, const char* why) {
    if(code!=cudaSuccess) throw std::runtime_error(std::string(why)+": "+cudaGetErrorString(code));
}
class Input {
    std::ifstream in;
public:
    explicit Input(const char* path):in(path,std::ios::binary) { need(in.good(),"open replay"); }
    unsigned long long word(int n) {
        unsigned long long v=0;
        while(n--) { int c=in.get();need(c!=EOF,"truncated replay");v=(v<<8)|(unsigned char)c; }
        return v;
    }
    int count(int cap=1<<26) { auto n=word(4);need(n<=(unsigned)cap,"replay count cap");return (int)n; }
    std::string name() { int n=count(1024);std::string s;while(n--)s.push_back((char)word(1));return s; }
    void finish() { need(in.get()==EOF,"replay trailing data"); }
};
struct ReplayResult { unsigned long long fp,digest,cycles;int valid; };
__global__ void replay(const long long* heap,const long long* roots,int vars,int count,
        ReplayResult* output) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    unsigned long long fp=0,digest=0;
    unsigned long long begin=clock64();
    bool valid=semanticCanonicalFingerprint(heap,roots+(size_t)i*vars,vars,&fp,&digest);
    unsigned long long elapsed=clock64()-begin;
    output[i]={fp,digest,elapsed,valid};
}
int main(int argc,char** argv) {
    try {
        need(argc==4,"fixture output-tsv observe=0|1");
        bool observe=std::stoi(argv[3])!=0;
        Input in(argv[1]);need(in.word(4)==0x53594d31,"fixture magic");
        gSemanticPendingFpPolynomial=in.word(8);
        int strings=in.count(65536);
        for(int i=0;i<strings;i++) {
            gSemanticPendingStringIds.push_back(in.word(8));gSemanticPendingStringTokens.push_back(in.count(INT_MAX));
            gSemanticPendingStringOffsets.push_back(gSemanticPendingStringChars.size());
            int n=in.count();while(n--)gSemanticPendingStringChars.push_back(in.word(2));
        }
        gSemanticPendingStringOffsets.push_back(gSemanticPendingStringChars.size());
        gSemanticPendingModelCount=in.count(65536);
        for(int i=0;i<gSemanticPendingModelCount;i++) {
            gSemanticPendingModelStrings.push_back(in.word(8));gSemanticPendingModelTypes.push_back(in.count(INT_MAX));
        }
        int permutations=in.count(65536);
        for(int i=0;i<permutations*gSemanticPendingModelCount;i++)gSemanticPendingPermutations.push_back(in.count());
        gSemanticPendingEnabled=true;gSemanticPendingPermutationCount=permutations;
        gSemanticPendingPageShift=12;gGenericHashCapacity=4096;
        check(cudaSetDevice(0),"device");
        printf("READ_ONLY_FIXTURE_REPLAY current_recursive_compare=true normal_bfs=false\n");
        cudaDeviceProp prop;check(cudaGetDeviceProperties(&prop,0),"properties");
        check(cudaDeviceSetLimit(cudaLimitStackSize,98304),"stack");
        size_t stack=0;check(cudaDeviceGetLimit(&stack,cudaLimitStackSize),"effective stack");
        printf("DEVICE %s cc=%d.%d stack=%zu observation=%d no_visited=true\n",prop.name,prop.major,prop.minor,stack,observe);
        check(initializeSemanticRuntime(),"semantic constants");
        std::ofstream out(argv[2]);need(out.good(),"output");
        out<<"depth\trepeat\tmode\tindex\tid\tfp\tdigest\tcycles\tselection_cycles\tcompare_calls\tselection_compare_calls\tmax_depth\tmax_frames\tevent_ms\tfp_cycles\tdigest_cycles\tfp_compares\tdigest_compares\n";
        int layers=in.count(12),total=0;
        for(int layer=1;layer<=layers;layer++) {
            int words=in.count();std::vector<long long> heap(words);for(auto& w:heap)w=(long long)in.word(8);
            int count=in.count(4096),vars=-1;
            std::vector<long long> roots;std::vector<std::string> ids;
            std::vector<unsigned long long> expected,identity;
            for(int i=0;i<count;i++) {
                ids.push_back(in.name());int n=in.count(128);need(vars<0||vars==n,"variable count");vars=n;
                for(int v=0;v<vars;v++)roots.push_back((long long)in.word(8));
                expected.push_back(in.word(8));identity.push_back(in.word(8));
            }
            const int originalCount=count;
            need(originalCount>0 && originalCount<=512,"finite fixed grid");
            const auto originalRoots=roots;
            for(int i=count;i<512;i++) {
                int src=i%originalCount;
                ids.push_back(ids[src]);expected.push_back(expected[src]);identity.push_back(identity[src]);
                roots.insert(roots.end(),originalRoots.begin()+src*vars,originalRoots.begin()+(src+1)*vars);
            }
            count=512;
            std::map<std::pair<int,int>,unsigned long long> priorDigests;
            printf("FIXED_GRID depth=%d originals=%d count=%d blocks=4 threads=128\n",layer,originalCount,count);
            long long *dh=nullptr,*dr=nullptr;ReplayResult* result=nullptr;SymReplayStats* stats=nullptr;
            check(cudaMalloc(&dh,heap.size()*8),"heap");check(cudaMalloc(&dr,roots.size()*8),"roots");
            check(cudaMalloc(&result,count*sizeof(ReplayResult)),"result");check(cudaMalloc(&stats,count*sizeof(SymReplayStats)),"stats");
            check(cudaMemcpy(dh,heap.data(),heap.size()*8,cudaMemcpyHostToDevice),"heap upload");
            check(cudaMemcpy(dr,roots.data(),roots.size()*8,cudaMemcpyHostToDevice),"roots upload");
            SymReplayStats* active=observe?stats:nullptr;
            check(cudaMemcpyToSymbol(symReplayStats,&active,sizeof(active)),"observer selection");
            cudaEvent_t start,end;check(cudaEventCreate(&start),"event");check(cudaEventCreate(&end),"event");
            for(int repeat=0;repeat<4;repeat++)for(int slot=0;slot<2;slot++) {
                int mode=(repeat&1)?1-slot:slot,perms=mode?1:permutations;
                check(cudaMemcpyToSymbol(dSemanticPermutationCount,&perms,sizeof(perms)),"permutation count");
                check(cudaMemset(stats,0,count*sizeof(SymReplayStats)),"clear stats");
                check(cudaEventRecord(start),"start");
                replay<<<(count+127)/128,128>>>(dh,dr,vars,count,result);
                check(cudaGetLastError(),"launch");check(cudaEventRecord(end),"end");check(cudaEventSynchronize(end),"finish");
                float ms=0;check(cudaEventElapsedTime(&ms,start,end),"elapsed");
                std::vector<ReplayResult> got(count);std::vector<SymReplayStats> observed(count);
                check(cudaMemcpy(got.data(),result,count*sizeof(ReplayResult),cudaMemcpyDeviceToHost),"results");
                check(cudaMemcpy(observed.data(),stats,count*sizeof(SymReplayStats),cudaMemcpyDeviceToHost),"observations");
                for(int i=0;i<count;i++) {
                    if(!got[i].valid||got[i].fp!=(mode?identity[i]:expected[i])) {
                        fprintf(stderr,"ORACLE_MISMATCH depth=%d repeat=%d mode=%d index=%d id=%s valid=%d gpu_fp=%016llx expected=%016llx digest=%016llx\n",
                                layer,repeat,mode,i,ids[i].c_str(),got[i].valid,got[i].fp,
                                mode?identity[i]:expected[i],got[i].digest);
                        need(false,"TLC canonical/identity fingerprint mismatch");
                    }
                    auto key=std::make_pair(mode,i);
                    auto prior=priorDigests.emplace(key,got[i].digest);
                    need(prior.second||prior.first->second==got[i].digest,"digest repeat mismatch");
                    auto s=observed[i];
                    out<<layer<<'\t'<<repeat<<'\t'<<(mode?"identity":"full")<<'\t'<<total+i<<'\t'<<ids[i]<<'\t'
                       <<std::hex<<got[i].fp<<'\t'<<got[i].digest<<std::dec<<'\t'<<got[i].cycles<<'\t'
                       <<s.selectionCycles<<'\t'<<s.compares<<'\t'<<s.selectionCompares<<'\t'<<s.maxDepth<<'\t'<<s.maxFrames<<'\t'<<ms<<'\t'<<s.fpCycles<<'\t'<<s.digestCycles<<'\t'<<s.fpCompares<<'\t'<<s.digestCompares<<'\n';
                }
                printf("REPLAY depth=%d repeat=%d mode=%s candidates=%d event_ms=%.6f oracle=PASS\n",layer,repeat,mode?"identity":"full",count,ms);
            }
            total+=count;check(cudaEventDestroy(start),"destroy event");check(cudaEventDestroy(end),"destroy event");
            active=nullptr;check(cudaMemcpyToSymbol(symReplayStats,&active,sizeof(active)),"detach observer");
            check(cudaFree(stats),"free stats");check(cudaFree(result),"free result");check(cudaFree(dr),"free roots");check(cudaFree(dh),"free heap");
        }
        in.finish();check(cudaDeviceSynchronize(),"quiesce");freeSemanticRuntime();
        out.flush();need(out.good(),"output flush");
        printf("REPLAY_PASS samples=%d layers=%d no_visited=true\n",total,layers);
    } catch(const std::exception& e) { fprintf(stderr,"REPLAY_FAIL %s\n",e.what());return 1; }
}
