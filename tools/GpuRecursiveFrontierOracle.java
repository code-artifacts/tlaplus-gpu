package tlc2.tool.gpu;

import java.nio.file.*;
import java.util.*;
import java.security.MessageDigest;
import tlc2.tool.*;
import tlc2.tool.impl.*;
import tlc2.util.Context;
import tlc2.util.FP64;
import util.ToolIO;
import util.SimpleFilenameToStream;

/** Independent CPU Next oracle over the complete representatives actually chosen by GPU visited. */
public final class GpuRecursiveFrontierOracle {
    static String hash(String canonical) throws Exception {
        byte[] digest=MessageDigest.getInstance("SHA-256").digest(canonical.getBytes(java.nio.charset.StandardCharsets.UTF_8));
        char[] hex=new char[digest.length*2];String digits="0123456789abcdef";
        for(int i=0;i<digest.length;i++){hex[2*i]=digits.charAt((digest[i]&255)>>>4);hex[2*i+1]=digits.charAt(digest[i]&15);}
        return new String(hex);
    }
    static String view(FastTool t,TLCState s) throws Exception {
        tlc2.value.impl.Value v=(tlc2.value.impl.Value)t.eval(t.getViewSpec(),Context.Empty,s);v.deepNormalize();
        return hash(GpuCurrentFrontierOracle.value(v));
    }
    static List<TLCState> frontier(TLCState prototype,int depth) throws Exception {
        List<TLCState> states=new ArrayList<>();
        CheckedValueEncoder.EncodedSemanticState template=CheckedValueEncoder.encodeSemanticState(prototype);
        long[] prefix;
        if(GpuCurrentFrontierOracle.field(GpuTlaCheckedFrontier.class,"cachedConstantHeap")==null)prefix=template.heap;
        else {java.lang.reflect.Method m=GpuTlaCheckedFrontier.class.getDeclaredMethod("fixedPrefixHeap");m.setAccessible(true);prefix=(long[])m.invoke(null);}
        for(Object batch:(Iterable<?>)GpuCurrentFrontierOracle.field(GpuTlaCheckedFrontier.class,"gpuCurrentSegments")) {
            long[] dynamic=(long[])GpuCurrentFrontierOracle.field(batch,"dynamicHeap");
            int[] roots=(int[])GpuCurrentFrontierOracle.field(batch,"absoluteRoots"),desc=(int[])GpuCurrentFrontierOracle.field(batch,"segmentDescriptors");
            for(int d=0;d<desc.length;d+=4) {
                long[] heap=Arrays.copyOf(prefix,prefix.length+desc[d+1]);System.arraycopy(dynamic,desc[d],heap,prefix.length,desc[d+1]);
                for(int offset=desc[d+2];offset<desc[d+2]+desc[d+3];offset+=template.roots.length)
                    states.add(CheckedValueEncoder.decodeSemanticState(template,heap,roots,offset,depth+TLCState.INIT_LEVEL));
            }
        }
        return states;
    }
    public static void main(String[] args) throws Exception {
        Path model=Paths.get(args[0]),out=Paths.get(args[3]);Files.createDirectories(out);
        ToolIO.setUserDir(model.toString());FP64.Init(80);
        FastTool t=new FastTool("",args[1],args[2],new SimpleFilenameToStream(new String[]{model.toString()}),Tool.Mode.MC);
        StateVec init=t.getInitStates();TLCState prototype=init.first();
        GpuCheckedAutoFrontier.init(131072,prototype.getVars().length,t,GpuCheckedExecutionPlan.select(t,init.size(),t.getModelConfig().getCheckDeadlock(),false),null,null);
        for(int i=0;i<init.size();i++)GpuCheckedAutoFrontier.appendInitial(init.elementAt(i));GpuCheckedAutoFrontier.finishInitial();
        Set<String> visited=new HashSet<>();List<TLCState> current=frontier(prototype,0);
        for(TLCState s:current)visited.add(view(t,s));
        int depth=0;long generated=0;
        while(!current.isEmpty()) {
            Set<String> expected=new TreeSet<>(),fullCandidates=new HashSet<>();
            for(TLCState source:current)for(Action action:t.getActions()) {
                StateVec successors=t.getNextStates(action,source);generated+=successors.size();
                for(int i=0;i<successors.size();i++) {
                    TLCState s=successors.elementAt(i);String id=view(t,s);
                    if(!visited.contains(id)) {expected.add(id);fullCandidates.add(hash(GpuCurrentFrontierOracle.plain(s)));}
                }
            }
            GpuCheckedAutoFrontier.step();List<TLCState> next=frontier(prototype,++depth);Set<String> actual=new TreeSet<>();
            for(TLCState s:next) {
                String id=view(t,s);if(!actual.add(id))throw new AssertionError("duplicate VIEW identity");
                if(!fullCandidates.contains(hash(GpuCurrentFrontierOracle.plain(s)))) {
                    Files.writeString(out.resolve("unexpected-representative.txt"),s.toString());throw new AssertionError("GPU representative is not a CPU successor");
                }
            }
            Files.write(out.resolve("cpu-views-"+depth+".sha256"),expected);Files.write(out.resolve("gpu-views-"+depth+".sha256"),actual);
            Set<String> missing=new TreeSet<>(expected);missing.removeAll(actual);Set<String> extra=new TreeSet<>(actual);extra.removeAll(expected);
            System.out.println("RECURSIVE_FRONTIER_ORACLE depth="+depth+" sources="+current.size()+" expected="+expected.size()+" actual="+actual.size()+" missing="+missing.size()+" extra="+extra.size()+" cpu_generated="+generated);
            if(!missing.isEmpty()||!extra.isEmpty()) {
                Files.write(out.resolve("missing.sha256"),missing);Files.write(out.resolve("extra.sha256"),extra);
                search: for(TLCState source:current)for(int action=0;action<t.getActions().length;action++) {
                    StateVec successors=t.getNextStates(t.getActions()[action],source);
                    for(int i=0;i<successors.size();i++)if(missing.contains(view(t,successors.elementAt(i)))) {
                        CheckedValueEncoder.EncodedSemanticState encoded=CheckedValueEncoder.encodeSemanticState(source);
                        Files.writeString(out.resolve("missing-source.heap"),Arrays.toString(encoded.heap));
                        Files.writeString(out.resolve("missing-source.roots"),Arrays.toString(encoded.roots));
                        Files.writeString(out.resolve("missing-source.txt"),source.toString());
                        Files.writeString(out.resolve("missing-target.txt"),successors.elementAt(i).toString());
                        Files.writeString(out.resolve("missing-action.txt"),action+" "+t.getActions()[action]);
                        break search;
                    }
                }
                throw new AssertionError("CPU/GPU Next VIEW set differs for identical source representatives");
            }
            visited.addAll(actual);current=next;
        }
        System.out.println("RECURSIVE_FRONTIER_ORACLE_COMPLETE distinct="+visited.size()+" depth="+depth+" cpu_generated="+generated+" full_representatives_verified=true");
    }
}
