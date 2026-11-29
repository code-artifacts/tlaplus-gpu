package tlc2.tool.gpu;

import java.nio.file.*;
import java.util.*;
import tlc2.tool.*;
import tlc2.tool.impl.FastTool;

/** Original MCno, explicit finite depth, allocation queries outside timed layers. */
public final class GpuVisitedResourceProbe {
    static void snapshot(String phase) throws Exception {
        System.out.println("VISITED_RESOURCE phase="+phase+" layout="
                +Arrays.toString(GPUCheckedKernel.semanticVisitedLayout(1)));
        System.out.println("VISITED_TRANSFER phase="+phase+" counters="
                +Arrays.toString(GPUCheckedKernel.genericFrontierTransferStats()));
        for(String line:Files.readAllLines(Paths.get("/proc/self/status")))
            if(line.startsWith("VmRSS:")||line.startsWith("VmHWM:")||line.startsWith("VmLck:"))
                System.out.println("VISITED_HOST phase="+phase+" "+line);
        Runtime r=Runtime.getRuntime();
        System.out.println("VISITED_JAVA phase="+phase+" used="+(r.totalMemory()-r.freeMemory())+" committed="+r.totalMemory()+" max="+r.maxMemory());
    }
    public static void main(String[] args) throws Exception {
        int depth=Integer.parseInt(args[0]);
        if(depth<1||depth>8)throw new IllegalArgumentException("capacity probe depth 1..8 only");
        FastTool tool=GpuLegacy64Checks.tool("experiment/simple/MultiPaxos-SMR","MultiPaxos_MC","MultiPaxos_MCno");
        GpuVisitedLayoutChecks.need(tool.livenessIsTrue()&&tool.getInvariants().length==2&&!tool.hasSymmetry()
                &&tool.getModelConfig().getCheckDeadlock(),"MCno contract");
        StateVec initial=tool.getInitStates();
        try {
            snapshot("context-before-init");
            GpuCheckedAutoFrontier.init(131072,initial.first().getVars().length,tool,
                    GpuCheckedExecutionPlan.select(tool,initial.size(),true,false),null,null);
            for(int i=0;i<initial.size();i++) {GpuModelWorkloadProbe.check(tool,initial.elementAt(i));GpuCheckedAutoFrontier.appendInitial(initial.elementAt(i));}
            GpuCheckedAutoFrontier.finishInitial();
            GpuVisitedLayoutChecks.need(GpuCheckedAutoFrontier.backendName().equals("CHECKED_AUTO_UNIFIED"),"backend");
            snapshot("init");
            for(int d=1;d<=depth;d++) {
                long[] before=GpuCheckedAutoFrontier.stats();long start=System.nanoTime();
                int accepted=GpuCheckedAutoFrontier.step();long[] after=GpuCheckedAutoFrontier.stats();
                System.out.printf("WORKLOAD_LAYER depth=%d sources=%d generated=%d accepted=%d distinct=%d wall_ms=%.6f%n",
                    d,before[2],after[0]-before[0],accepted,after[1],(System.nanoTime()-start)/1e6);
                GpuVisitedLayoutChecks.need(after[3]==d&&accepted>0,"committed depth");
                snapshot("layer-"+d);
            }
            System.out.println("WORKLOAD_BOUNDED_COMPLETE full_model=false");
        } finally {
            GpuVisitedLayoutChecks.cleanup();snapshot("native-cleanup");
            System.out.println("WORKLOAD_NATIVE_CLEANUP_COMPLETE");
        }
    }
}
