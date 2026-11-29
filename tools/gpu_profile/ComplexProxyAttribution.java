package tlc2.tool.gpu;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.*;
import java.util.*;
import tlc2.tool.*;
import tlc2.tool.impl.*;
import tlc2.util.FP64;
import tlc2.value.impl.ModelValue;
import util.SimpleFilenameToStream;
import util.ToolIO;

/** Complete-value proxy from old deep candidates; no original visited history. */
public final class ComplexProxyAttribution {
    private static final Path MODEL=Paths.get("/root/tlaplus-gpu/experiment/simple/MultiPaxos-SMR");

    private static TLCState read(ByteBuffer data, CheckedValueEncoder.EncodedSemanticState template,
            long[] heap,int[] roots) {
        TLCState state=CheckedValueEncoder.decodeSemanticState(template,heap,roots,0,TLCState.INIT_LEVEL);
        CheckedValueEncoder.EncodedSemanticState encoded=CheckedValueEncoder.encodeSemanticState(state);
        TLCState roundtrip=CheckedValueEncoder.decodeSemanticState(encoded,encoded.heap,encoded.roots,0,TLCState.INIT_LEVEL);
        if(!GpuCurrentFrontierOracle.plain(state).equals(GpuCurrentFrontierOracle.plain(roundtrip)))
            throw new AssertionError("source/target full-value roundtrip");
        return state;
    }

    public static void main(String[] args) throws Exception {
        Path input=Paths.get(args[0]),out=Paths.get(args[1]);
        FP64.Init(80);ToolIO.setUserDir(MODEL.toString());
        FastTool tool=new FastTool("","MultiPaxos_MC","MultiPaxos_MCno",
                new SimpleFilenameToStream(new String[]{MODEL.toString()}),Tool.Mode.MC);
        if(tool.hasSymmetry()||tool.getViewSpec()!=null||!tool.livenessIsTrue())throw new AssertionError("MCno contract");
        TLCState initial=tool.getInitStates().first();
        GpuCheckedTlaSuccessorCompiler.compileActions(tool,initial,tool.getActions(),tool.getInvariants(),tool.getImpliedActions(),null,true);
        CheckedValueEncoder.EncodedSemanticState template=CheckedValueEncoder.encodeSemanticState(initial);
        Map<String,TLCState> sources=new LinkedHashMap<>();
        int selected=0;
        List<Path> files=new ArrayList<>();
        try(java.util.stream.Stream<Path> stream=Files.list(input)){stream.sorted().forEach(files::add);}
        for(Path file:files) {
            if(Files.size(file)>2*1024*1024)throw new AssertionError("compact input size");
            ByteBuffer data=ByteBuffer.wrap(Files.readAllBytes(file)).order(ByteOrder.LITTLE_ENDIAN);
            if(data.getLong()!=0x4250524f58593031L||data.getLong()!=1)throw new AssertionError("proxy schema");
            int vars=Math.toIntExact(data.getLong()),words=Math.toIntExact(data.getLong()),models=Math.toIntExact(data.getLong());
            data.getLong();data.getLong();data.getLong();
            if(vars!=template.roots.length||models!=ModelValue.mvs.length)throw new AssertionError("registry length");
            for(ModelValue model:ModelValue.mvs)if(data.getLong()!=CheckedValueEncoder.stableStringId(model.val.toString())||data.getLong()!=model.type)
                throw new AssertionError("model registry identity/order");
            int[] sr=new int[vars],tr=new int[vars];for(int i=0;i<vars;i++)sr[i]=Math.toIntExact(data.getLong());
            for(int i=0;i<vars;i++)tr[i]=Math.toIntExact(data.getLong());
            long[] heap=new long[words];for(int i=0;i<words;i++)heap[i]=data.getLong();
            if(data.hasRemaining())throw new AssertionError("trailing compact data");
            TLCState source=read(data,template,heap,sr),target=read(data,template,heap,tr);
            GpuModelWorkloadProbe.check(tool,source);GpuModelWorkloadProbe.check(tool,target);
            String sk=GpuCurrentFrontierOracle.plain(source),tk=GpuCurrentFrontierOracle.plain(target);
            boolean found=false;
            for(Action action:tool.getActions()) {
                StateVec next=tool.getNextStates(action,source);
                for(int i=0;i<next.size();i++)if(GpuCurrentFrontierOracle.plain(next.elementAt(i)).equals(tk))found=true;
            }
            if(!found)throw new AssertionError("saved target not in current MCno Next");
            sources.putIfAbsent(sk,source);selected++;
        }
        Files.write(out.resolve("sources.states"),new TreeSet<>(sources.keySet()));
        List<String> candidateRows=new ArrayList<>();Map<String,TLCState> targets=new LinkedHashMap<>();
        long candidates=0;
        for(Map.Entry<String,TLCState> entry:sources.entrySet())for(Action action:tool.getActions()) {
            StateVec next=tool.getNextStates(action,entry.getValue());candidates+=next.size();
            if(candidates>4096)throw new AssertionError("proxy candidate budget");
            for(int i=0;i<next.size();i++) {
                TLCState target=next.elementAt(i);GpuModelWorkloadProbe.check(tool,target);
                String key=GpuCurrentFrontierOracle.plain(target);targets.putIfAbsent(key,target);
                candidateRows.add(entry.getKey()+"\t"+key);
            }
        }
        Collections.sort(candidateRows);Files.write(out.resolve("cpu-candidates.states"),candidateRows);
        TreeSet<String> expected=new TreeSet<>(targets.keySet());expected.removeAll(sources.keySet());
        Files.write(out.resolve("expected.states"),expected);
        GpuCheckedExecutionPlan plan=GpuCheckedExecutionPlan.select(tool,sources.size(),tool.getModelConfig().getCheckDeadlock(),false);
        try {
            GpuCheckedAutoFrontier.init(131072,template.roots.length,tool,plan,null,null);
            for(TLCState source:sources.values())GpuCheckedAutoFrontier.appendInitial(source);
            GpuCheckedAutoFrontier.finishInitial();
            if(!"CHECKED_AUTO_UNIFIED".equals(GpuCheckedAutoFrontier.backendName()))throw new AssertionError("backend");
            long start=System.nanoTime();long[] before=GpuCheckedAutoFrontier.stats();
            int accepted=GpuCheckedAutoFrontier.step();long wall=System.nanoTime()-start;
            long[] after=GpuCheckedAutoFrontier.stats();
            GpuCurrentFrontierOracle.gpuDump(tool,initial,out,1);
            List<String> actual=Files.readAllLines(out.resolve("accepted-01.states"));
            if(!new TreeSet<>(actual).equals(expected)||actual.size()!=expected.size())throw new AssertionError("GPU accepted full-value parity");
            if(after[0]-before[0]!=candidates)throw new AssertionError("generated candidate count");
            for(String line:Files.readAllLines(Paths.get("/proc/self/maps")))if(line.contains("libtlc_gpu_checked_semantic.so"))System.out.println("PROXY_LIBRARY_MAP "+line);
            System.out.printf("COMPLEX_PROXY_PASS selected=%d sources=%d candidates=%d targets=%d accepted=%d step_wall_ms=%.6f full_values=true old_visited_replayed=false%n",
                    selected,sources.size(),candidates,targets.size(),accepted,wall/1e6);
        } finally {
            GPUCheckedKernel.genericFrontierInit(0,0,0,0,0,false,0,0,0,0,0,0,0,0,0,0,-1,0,-1,0,0L,null,null,false,false,false,false);
        }
    }
}
