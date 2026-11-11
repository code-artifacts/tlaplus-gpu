package tlc2.tool.gpu;

import java.nio.file.*;
import java.util.*;
import tlc2.tool.*;
import tlc2.tool.impl.*;
import tlc2.tool.liveness.LiveCheck;
import tlc2.util.FP64;
import tlc2.util.SetOfStates;
import tlc2.util.statistics.DummyBucketStatistics;
import util.SimpleFilenameToStream;
import util.ToolIO;

/** Diagnostic CPU phase clocks; not a non-recording baseline sample. */
public final class GpuModelCpuPhases {
    public static void main(String[] args)throws Exception{
        if(args.length!=5)throw new IllegalArgumentException("model module cfg depth output");
        int limit=Integer.parseInt(args[3]);if(limit<1||limit>12)throw new IllegalArgumentException("1..12");
        Path model=Paths.get(args[0]).toAbsolutePath(),out=Paths.get(args[4]);Files.createDirectories(out);
        FP64.Init(80);ToolIO.setUserDir(model.toString());
        FastTool tool=new FastTool("",args[1],args[2],new SimpleFilenameToStream(new String[]{model.toString()}),Tool.Mode.MC);
        LiveCheck live=tool.livenessIsTrue()?null:new LiveCheck(tool,Files.createDirectory(out.resolve("live")).toString(),new DummyBucketStatistics());
        try{
            GpuModelWorkloadProbe.Initial init=new GpuModelWorkloadProbe.Initial(4096);
            tool.getInitStates(init);
            GpuCheckedTlaSuccessorIR ir=GpuCheckedTlaSuccessorCompiler.compileActions(tool,init.states.get(0),tool.getActions(),tool.getInvariants(),tool.getImpliedActions(),live,true);
            Set<Integer> device=new HashSet<>();for(int x:ir.invariantOrdinals())device.add(x);
            Map<Long,TLCState> frontier=new TreeMap<>();
            for(TLCState state:init.states){GpuModelWorkloadProbe.check(tool,state);frontier.putIfAbsent(state.fingerPrint(tool),state);}
            Set<Long> visited=new TreeSet<>(frontier.keySet());
            if(live!=null)for(TLCState s:frontier.values())live.addInitState(tool,s,s.fingerPrint(tool));
            for(int depth=1;depth<=limit&&!frontier.isEmpty();depth++){
                long begin=System.nanoTime(),generated=0,nextNs=0,fpNs=0,invNs=0,actionNs=0,graphNs=0,bytes=0;
                Map<Long,TLCState> next=new TreeMap<>();
                for(TLCState source:frontier.values()){
                    long sourceCount=0;SetOfStates successors=live==null?null:new SetOfStates(16);
                    for(Action action:tool.getActions()){
                        long tick=System.nanoTime();StateVec states=tool.getNextStates(action,source);nextNs+=System.nanoTime()-tick;
                        generated+=states.size();sourceCount+=states.size();if(generated>1048576)throw new IllegalStateException("candidate cap");
                        for(int i=0;i<states.size();i++){
                            TLCState s=states.elementAt(i);if(!tool.isGoodState(s))throw new AssertionError("incomplete");
                            tick=System.nanoTime();long fp=s.fingerPrint(tool);boolean unseen=visited.add(fp);fpNs+=System.nanoTime()-tick;
                            tick=System.nanoTime();for(int inv=0;inv<tool.getInvariants().length;inv++)
                                if((unseen||device.contains(inv))&&!tool.isValid(tool.getInvariants()[inv],s))throw new AssertionError("invariant");
                            invNs+=System.nanoTime()-tick;
                            tick=System.nanoTime();for(Action property:tool.getImpliedActions())if(!tool.isValid(property,source,s))throw new AssertionError("action property");actionNs+=System.nanoTime()-tick;
                            if(successors!=null)successors.put(s);if(unseen)next.put(fp,s);
                        }
                    }
                    if(sourceCount==0&&tool.getModelConfig().getCheckDeadlock())throw new AssertionError("deadlock");
                    if(successors!=null){long tick=System.nanoTime();successors.put(source);live.addNextStates(tool,new TLCState[]{source},new SetOfStates[]{successors});graphNs+=System.nanoTime()-tick;}
                }
                if(next.size()>131072||visited.size()>262144)throw new IllegalStateException("state cap");
                System.out.printf("CPU_PHASE depth=%d sources=%d generated=%d accepted=%d next_ns=%d fingerprint_and_visited_ns=%d invariants_ns=%d action_ns=%d labels_graph_ns=%d layer_ns=%d%n",
                        depth,frontier.size(),generated,next.size(),nextNs,fpNs,invNs,actionNs,graphNs,System.nanoTime()-begin);
                frontier=next;
            }
            System.out.println("CPU_PHASE_BOUNDED_COMPLETE temporal_decision=NOT_REQUESTED");
        }finally{if(live!=null)live.close();}
    }
}
