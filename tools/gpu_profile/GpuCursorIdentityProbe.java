package tlc2.tool.gpu;

import java.nio.file.*;
import java.util.*;
import tlc2.tool.*;
import tlc2.tool.impl.*;
import tlc2.util.FP64;
import util.SimpleFilenameToStream;
import util.ToolIO;

/** Actual MCno prefix values through the existing identity-only validation JNI. */
public final class GpuCursorIdentityProbe {
    public static void main(String[] args) throws Exception {
        Path model=Paths.get("/root/tlaplus-gpu/experiment/simple/MultiPaxos-SMR");
        Path out=Paths.get(args[0]);Files.createDirectories(out);
        FP64.Init(80);ToolIO.setUserDir(model.toString());
        FastTool tool=new FastTool("","MultiPaxos_MC","MultiPaxos_MCno",
                new SimpleFilenameToStream(new String[]{model.toString()}),Tool.Mode.MC);
        boolean normalized = "normalized64".equals(System.getProperty("tlc.gpu.checked.identity"));
        if(tool.hasSymmetry()||tool.getViewSpec()!=null||!tool.livenessIsTrue())throw new AssertionError("MCno contract");
        TLCState initial=tool.getInitStates().first();
        GpuCheckedTlaSuccessorCompiler.compileActions(tool,initial,tool.getActions(),tool.getInvariants(),tool.getImpliedActions(),null,true);
        Map<String,TLCState> frontier=new TreeMap<>();frontier.put(GpuCurrentFrontierOracle.plain(initial),initial);
        Set<String> visited=new HashSet<>(frontier.keySet());List<TLCState> samples=new ArrayList<>();
        List<String> rows=new ArrayList<>();
        for(int depth=1;depth<=8;++depth) {
            Map<String,TLCState> next=new TreeMap<>();int generated=0;
            for(TLCState source:frontier.values())for(Action action:tool.getActions()) {
                StateVec targets=tool.getNextStates(action,source);generated+=targets.size();
                if(generated>1048576)throw new AssertionError("bounded candidates");
                for(int i=0;i<targets.size();++i) {
                    TLCState target=targets.elementAt(i);GpuModelWorkloadProbe.check(tool,target);
                    String key=GpuCurrentFrontierOracle.plain(target);
                    if(visited.add(key))next.put(key,target);
                }
            }
            int selected=0;
            for(Map.Entry<String,TLCState> entry:next.entrySet()) {
                if(selected++==16)break;samples.add(entry.getValue());rows.add(depth+"\t"+entry.getKey());
            }
            frontier=next;
        }
        Files.write(out.resolve("input-values.tsv"),rows);
        List<Long> words=new ArrayList<>(),rootWords=new ArrayList<>();List<String> cpu=new ArrayList<>();
        for(TLCState state:samples) {
            CheckedValueEncoder.EncodedSemanticState encoded=CheckedValueEncoder.encodeSemanticState(state);
            int base=words.size();for(long word:CheckedValueEncoder.rebasedSemanticHeap(encoded.heap,base))words.add(word);
            for(int root:encoded.roots)rootWords.add((long)base+root);
            cpu.add(String.format("%016x",state.fingerPrint(tool)));
        }
        Files.write(out.resolve("cpu-fp.tsv"),cpu);
        long[] heap=words.stream().mapToLong(Long::longValue).toArray();
        long[] roots=rootWords.stream().mapToLong(Long::longValue).toArray();
        int vars=initial.getVars().length;
        GpuCheckedExecutionPlan plan=GpuCheckedExecutionPlan.select(tool,1,true,false);
        try {
            GpuCheckedAutoFrontier.init(131072,vars,tool,plan,null,null);
            GpuCheckedAutoFrontier.appendInitial(initial);GpuCheckedAutoFrontier.finishInitial();
            long[] reference=null;
            for(int repeat=-1;repeat<3;++repeat) {
                long start=System.nanoTime();
                long[] result=GPUCheckedKernel.semanticValidationIdentity(heap,roots,vars,false);
                long wall=System.nanoTime()-start;
                if(reference==null)reference=result;else if(!Arrays.equals(reference,result))throw new AssertionError("repeat identity");
                List<String> output=new ArrayList<>();
                for(int i=0;i<samples.size();++i) {
                    if (normalized) {
                        if (result[2*i+1] != 0) throw new AssertionError("normalized64 digest slot");
                    } else if (!cpu.get(i).equals(String.format("%016x", result[2*i]))) {
                        throw new AssertionError("CPU FP64");
                    }
                    output.add(String.format("%016x\t%016x",result[2*i],result[2*i+1]));
                }
                if(repeat==0)Files.write(out.resolve("fp-digest.tsv"),output);
                System.out.printf("IDENTITY_ONLY repeat=%d states=%d vars=%d jni_wall_ms=%.6f cpu_fp=%s%n",
                        repeat,samples.size(),vars,wall/1e6,normalized ? "UNUSED" : "PASS");
            }
            System.out.println("IDENTITY_PROBE_PASS no_next_gpu=true no_visited_probe=true selected_shallow_prefix=true");
        } finally {
            GPUCheckedKernel.genericFrontierInit(0,0,0,0,0,false,0,0,0,0,0,0,0,0,0,0,-1,0,-1,0,0L,null,null,false,false,false,false);
        }
    }
}
