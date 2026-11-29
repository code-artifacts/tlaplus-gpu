package tlc2.tool.gpu;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.*;
import java.util.*;
import tlc2.tool.*;
import tlc2.tool.impl.*;
import tlc2.util.FP64;
import util.SimpleFilenameToStream;
import util.ToolIO;

/** Independent CPU candidate oracle for small nonsymmetric full-state fixtures, FP80. */
public final class FocusedTraceOracle {
    private static final Map<String,Long> ids = new HashMap<>();
    private static final Map<Long,String> states = new HashMap<>();
    private static final TreeMap<String,String> digests = new TreeMap<>();

    private static TLCState decode(CheckedValueEncoder.EncodedSemanticState template,
            long[] heap, int[] roots) {
        for (int root : roots) if (root < 0 || root >= heap.length)
            throw new AssertionError("root outside heap");
        return CheckedValueEncoder.decodeSemanticState(template, heap, roots, 0, TLCState.INIT_LEVEL);
    }

    private static Map<String,Integer> successors(FastTool tool, TLCState source) {
        Map<String,Integer> result = new TreeMap<>();
        for (Action action : tool.getActions()) {
            StateVec values = tool.getNextStates(action, source);
            for (int i=0;i<values.size();++i) {
                TLCState target=values.elementAt(i); GpuModelWorkloadProbe.check(tool,target);
                result.merge(GpuCurrentFrontierOracle.plain(target),1,Integer::sum);
            }
        }
        return result;
    }

    public static void main(String[] args) throws Exception {
        Path model=Paths.get(args[0]), trace=Paths.get(args[3]), output=Paths.get(args[4]);
        ToolIO.setUserDir(model.toString());FP64.Init(80);
        FastTool tool=new FastTool("",args[1],args[2],
                new SimpleFilenameToStream(new String[]{model.toString()}),Tool.Mode.MC);
        if (tool.hasSymmetry() || tool.getViewSpec()!=null || !tool.livenessIsTrue())
            throw new IllegalArgumentException("oracle restricted to nonsymmetric full-state fixtures without temporal properties");
        StateVec init=tool.getInitStates();
        CheckedValueEncoder.EncodedSemanticState template=CheckedValueEncoder.encodeSemanticState(init.first());
        Set<String> seen=new HashSet<>(), expectedFrontier=new HashSet<>();
        for(int i=0;i<init.size();++i){String key=GpuCurrentFrontierOracle.plain(init.elementAt(i));seen.add(key);expectedFrontier.add(key);}
        List<Path> files=new ArrayList<>();
        try(java.util.stream.Stream<Path> stream=Files.list(trace)){stream.filter(p->p.toString().endsWith(".bin")).sorted().forEach(files::add);}
        if(files.isEmpty())throw new AssertionError("no native trace");
        int previousDepth=0;long candidates=0,newCount=0;
        Set<String> layerSources=new HashSet<>(), layerNew=new HashSet<>();
        Map<String,Integer> layerInsertions=new HashMap<>();
        for(Path file:files) {
            if(Files.size(file)>64L*1024*1024)throw new AssertionError("small fixture budget");
            ByteBuffer data=ByteBuffer.wrap(Files.readAllBytes(file)).order(ByteOrder.LITTLE_ENDIAN);
            long magic=data.getLong();int vars=Math.toIntExact(data.getLong()),words=Math.toIntExact(data.getLong());
            int width=Math.toIntExact(data.getLong()),count=Math.toIntExact(data.getLong());
            long sourceBase=data.getLong();int sources=Math.toIntExact(data.getLong()),depth=Math.toIntExact(data.getLong());
            if(magic!=0x4650524f46494c31L || vars!=template.roots.length || width!=5+2*vars || count<0 || sources<=0 || sourceBase<0)
                throw new AssertionError("trace header");
            if(depth!=previousDepth) {
                if(previousDepth!=0) {
                    verifyLayer(layerSources,expectedFrontier,layerNew,layerInsertions);
                    seen.addAll(layerNew);expectedFrontier=new HashSet<>(layerNew);
                }
                if(depth!=previousDepth+1)throw new AssertionError("missing layer");
                layerSources.clear();layerNew.clear();layerInsertions.clear();previousDepth=depth;
            }
            long[] heap=new long[words];for(int i=0;i<words;++i)heap[i]=data.getLong();
            Map<Integer,String> sourceNames=new HashMap<>();Map<String,Map<String,Integer>> remaining=new HashMap<>();
            for(int s=0;s<sources;++s) {
                int[] roots=new int[vars];for(int v=0;v<vars;++v)roots[v]=data.getInt();
                TLCState state=decode(template,heap,roots);String key=GpuCurrentFrontierOracle.plain(state);
                if(!layerSources.add(key))throw new AssertionError("duplicate source coverage");
                sourceNames.put(s,key);remaining.put(key,successors(tool,state));
            }
            for(int i=0;i<count;++i) {
                int source=Math.toIntExact(data.getLong());long fp=data.getLong(),digest=data.getLong(),id=data.getLong(),inserted=data.getLong();
                int[] sr=new int[vars],tr=new int[vars];
                for(int v=0;v<vars;++v)sr[v]=Math.toIntExact(data.getLong());
                for(int v=0;v<vars;++v)tr[v]=Math.toIntExact(data.getLong());
                String sk=GpuCurrentFrontierOracle.plain(decode(template,heap,sr));
                if(!sk.equals(sourceNames.get(source)))throw new AssertionError("candidate source mismatch");
                TLCState target=decode(template,heap,tr);String tk=GpuCurrentFrontierOracle.plain(target);
                Map<String,Integer> list=remaining.get(sk);Integer n=list.get(tk);
                if(n==null)throw new AssertionError("extra native candidate");
                if(n==1)list.remove(tk);else list.put(tk,n-1);
                if(target.fingerPrint(tool)!=fp)throw new AssertionError("CPU/native numeric FP mismatch");
                String hex=Long.toUnsignedString(digest,16), oldDigest=digests.putIfAbsent(tk,hex);
                if(oldDigest!=null && !oldDigest.equals(hex))throw new AssertionError("digest changed for same full state");
                if(id<=0 || (inserted!=0 && inserted!=1))throw new AssertionError("invalid ID/classification");
                Long oldId=ids.putIfAbsent(tk,id);String oldState=states.putIfAbsent(id,tk);
                if((oldId!=null && oldId!=id) || (oldState!=null && !oldState.equals(tk)))throw new AssertionError("stable ID bijection");
                if(!seen.contains(tk))layerNew.add(tk);
                if(inserted==1){layerInsertions.merge(tk,1,Integer::sum);++newCount;}
                ++candidates;
            }
            if(data.hasRemaining())throw new AssertionError("trailing trace data");
            for(Map<String,Integer> list:remaining.values())if(!list.isEmpty())throw new AssertionError("missing native candidates");
        }
        verifyLayer(layerSources,expectedFrontier,layerNew,layerInsertions);
        List<String> rows=new ArrayList<>();for(Map.Entry<String,String> e:digests.entrySet())rows.add(e.getKey()+"\t"+e.getValue());
        Files.write(output,rows);
        System.out.printf("FOCUSED_TRACE_ORACLE_PASS layers=%d candidates=%d new=%d ids=%d full_candidate_multiset=true numeric_fp=true classification=true stable_id_bijection=true digest_cross_run=COMPARE_OUTPUT_FILES%n",
                previousDepth,candidates,newCount,ids.size());
    }

    private static void verifyLayer(Set<String> sources,Set<String> expected,Set<String> fresh,Map<String,Integer> inserted) {
        if(!sources.equals(expected))throw new AssertionError("incomplete/extra frontier source coverage");
        if(!inserted.keySet().equals(fresh))throw new AssertionError("new/existing classification mismatch");
        for(int n:inserted.values())if(n!=1)throw new AssertionError("multiple stable IDs allocated for one new state");
    }
}
