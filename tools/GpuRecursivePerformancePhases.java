package tlc2.tool.gpu;

import java.nio.file.*;
import tlc2.tool.*;
import tlc2.tool.impl.*;
import tlc2.tool.liveness.LiveCheck;
import tlc2.util.FP64;
import tlc2.util.statistics.DummyBucketStatistics;
import util.SimpleFilenameToStream;
import util.ToolIO;

/** Full finite run through existing GPU entry points, with phase timing only. */
public final class GpuRecursivePerformancePhases {
    public static void main(String[] args) throws Exception {
        Path model=Paths.get(args[0]),out=Paths.get(args[3]);Files.createDirectories(out);
        ToolIO.setUserDir(model.toString());FP64.Init(80);
        FastTool tool=new FastTool("",args[1],args[2],
                new SimpleFilenameToStream(new String[]{model.toString()}),Tool.Mode.MC);
        StateVec init=tool.getInitStates();
        LiveCheck live=tool.livenessIsTrue()?null:new LiveCheck(tool,
                Files.createDirectory(out.resolve("live")).toString(),new DummyBucketStatistics());
        try {
            long begin=System.nanoTime();
            GpuCheckedAutoFrontier.init(131072,init.first().getVars().length,tool,
                    GpuCheckedExecutionPlan.select(tool,init.size(),tool.getModelConfig().getCheckDeadlock(),live!=null),null,live);
            for(int i=0;i<init.size();i++) {
                GpuModelWorkloadProbe.check(tool,init.elementAt(i));
                GpuCheckedAutoFrontier.appendInitial(init.elementAt(i));
            }
            GpuCheckedAutoFrontier.finishInitial();
            double initializeMs=(System.nanoTime()-begin)/1e6;
            begin=System.nanoTime();int depth=0;
            while(GpuCheckedAutoFrontier.stats()[2]>0) {GpuCheckedAutoFrontier.step();depth++;}
            double exploreMs=(System.nanoTime()-begin)/1e6;
            long[] stats=GpuCheckedAutoFrontier.stats();
            begin=System.nanoTime();int result=live==null?0:live.finalCheck(tool);
            double liveMs=(System.nanoTime()-begin)/1e6;
            if(result!=0)throw new AssertionError("final liveness result="+result);
            System.out.printf("RECURSIVE_PHASES_COMPLETE generated=%d distinct=%d queue=%d depth=%d initialize_ms=%.6f explore_ms=%.6f live_ms=%.6f temporal=%s%n",
                    stats[0]+init.size(),stats[1],stats[2],depth,initializeMs,exploreMs,liveMs,live!=null);
        } finally {
            AutoCloseable pipeline=(AutoCloseable)GpuCurrentFrontierOracle.field(GpuTlaCheckedFrontier.class,"csrPipeline");
            if(pipeline!=null)pipeline.close();
            GPUCheckedKernel.genericFrontierInit(0,0,0,0,0,false,0,0,0,0,0,0,0,0,0,0,-1,0,-1,0,0L,null,null,false,false,false,false);
            if(live!=null)live.close();
        }
        System.exit(0);
    }
}
