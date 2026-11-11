package tlc2.tool.gpu;

import java.nio.file.*;
import java.util.*;
import tlc2.tool.*;
import tlc2.tool.impl.*;
import tlc2.tool.liveness.LiveCheck;
import tlc2.util.FP64;
import tlc2.util.statistics.DummyBucketStatistics;
import util.SimpleFilenameToStream;
import util.ToolIO;

/** Original CoffeeCan3000 configuration, explicitly sampled 32 Init states.
 * Four-step regression only; no claim about the full initial graph or liveness.
 */
public final class GpuRepairCoffeeSlice {
    public static void main(String[] args) throws Exception {
        Path out=Paths.get(args[0]);Files.createDirectories(out);
        Path model=Paths.get("experiment/simple/CoffeeCan").toAbsolutePath();
        ToolIO.setUserDir(model.toString());FP64.Init(80);
        FastTool tool=new FastTool("","CoffeeCan","CoffeeCan3000Beans",
            new SimpleFilenameToStream(new String[]{model.toString()}),Tool.Mode.MC);
        GpuModelWorkloadProbe.Initial initial=new GpuModelWorkloadProbe.Initial(32);
        try{tool.getInitStates(initial);}catch(GpuModelWorkloadProbe.InitLimit expected){}
        GpuSharedRuntimeChecks.need(initial.states.size()==32,"32 real Init inputs required");
        Map<String,TLCState> frontier=new TreeMap<>();Set<String> visited=new HashSet<>();
        for(TLCState s:initial.states){GpuModelWorkloadProbe.check(tool,s);frontier.put(GpuCurrentFrontierOracle.plain(s),s);visited.add(GpuCurrentFrontierOracle.plain(s));}
        List<List<String>> accepted=new ArrayList<>();List<Long> generated=new ArrayList<>();
        accepted.add(new ArrayList<>(frontier.keySet()));
        for(int depth=1;depth<=4;depth++) {
            Map<String,TLCState> next=new TreeMap<>();long count=0;
            for(TLCState source:frontier.values()) {
                int sourceCount=0;
                for(Action action:tool.getActions()) {
                    StateVec states=tool.getNextStates(action,source);sourceCount+=states.size();count+=states.size();
                    for(int i=0;i<states.size();i++){
                        TLCState target=states.elementAt(i);GpuModelWorkloadProbe.check(tool,target);
                        for(Action property:tool.getImpliedActions())GpuSharedRuntimeChecks.need(tool.isValid(property,source,target),"CPU action property");
                        String value=GpuCurrentFrontierOracle.plain(target);if(visited.add(value))next.put(value,target);
                    }
                }
                GpuSharedRuntimeChecks.need(sourceCount>0||!tool.getModelConfig().getCheckDeadlock(),"CPU deadlock");
            }
            generated.add(count);accepted.add(new ArrayList<>(next.keySet()));frontier=next;
        }
        LiveCheck live=new LiveCheck(tool,Files.createDirectory(out.resolve("live")).toString(),new DummyBucketStatistics());
        try {
            GpuCheckedAutoFrontier.init(131072,initial.states.get(0).getVars().length,tool,
                GpuCheckedExecutionPlan.select(tool,initial.states.size(),tool.getModelConfig().getCheckDeadlock(),true),null,live);
            for(TLCState s:initial.states)GpuCheckedAutoFrontier.appendInitial(s);
            GpuCheckedAutoFrontier.finishInitial();
            for(int d=0;d<=4;d++) {
                if(d>0){long before=GpuCheckedAutoFrontier.stats()[0],begin=System.nanoTime();GpuCheckedAutoFrontier.step();
                    long count=GpuCheckedAutoFrontier.stats()[0]-before;
                    GpuSharedRuntimeChecks.need(count==generated.get(d-1),"candidate count");
                    System.out.printf("COFFEE_SLICE_LAYER depth=%d generated=%d accepted=%d wall_ms=%.6f%n",d,count,accepted.get(d).size(),(System.nanoTime()-begin)/1e6);}
                GpuCurrentFrontierOracle.gpuDump(tool,initial.states.get(0),out,d);
                List<String> actual=Files.readAllLines(out.resolve(String.format("accepted-%02d.states",d)));
                GpuSharedRuntimeChecks.need(actual.equals(accepted.get(d)),"exact accepted values at "+d);
            }
            System.out.println("COFFEE_SLICE_PASS init=32 depth=4 original_config=true full_init=false temporal_decision=NOT_REQUESTED");
        } finally {
            AutoCloseable pipeline=(AutoCloseable)GpuCurrentFrontierOracle.field(GpuTlaCheckedFrontier.class,"csrPipeline");
            if(pipeline!=null)pipeline.close();
            GPUCheckedKernel.genericFrontierInit(0,0,0,0,0,false,0,0,0,0,0,0,0,0,0,0,-1,0,-1,0,0L,null,null,false,false,false,false);
            live.close();
        }
    }
}
