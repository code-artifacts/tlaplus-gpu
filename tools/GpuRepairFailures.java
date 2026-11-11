package tlc2.tool.gpu;

import java.nio.file.*;
import tlc2.tool.*;
import tlc2.tool.impl.*;
import tlc2.tool.liveness.LiveCheck;
import tlc2.util.FP64;
import tlc2.util.statistics.DummyBucketStatistics;
import util.SimpleFilenameToStream;
import util.ToolIO;

/** Actual JNI commit and CSR failures, never a substitute for property evaluation. */
public final class GpuRepairFailures {
    public static void main(String[] args) throws Exception {
        String kind=args[0];boolean csr=kind.equals("csr");
        if(kind.equals("accepted-capacity")) {
            System.setProperty("tlc.gpu.generic.frontier.segment.max.states","1024");
            System.setProperty("tlc.gpu.generic.gpu.segment.accepted.max.states","1024");
            System.setProperty("tlc.gpu.generic.gpu.segment.output.max.states","1024");
        }
        if(kind.equals("heap"))System.setProperty("tlc.gpu.generic.heap.extra.words","0");
        if(csr) {
            System.setProperty("tlc.gpu.checked.test.hooks","true");
            System.setProperty("tlc.gpu.checked.test.csr.fail.packet","1");
        }
        Path model=Paths.get("gpu_generic_tests").toAbsolutePath();ToolIO.setUserDir(model.toString());FP64.Init(80);
        String module=csr?"GGpuFairnessLabelsSmall":kind.equals("accepted-capacity")?"GGpuRepairCapacity":"GGpuSharedChecks";
        String cfg=csr||kind.equals("accepted-capacity")?module:"GGpuSharedCapacity";
        FastTool tool=new FastTool("",module,cfg,new SimpleFilenameToStream(new String[]{model.toString()}),Tool.Mode.MC);
        LiveCheck live=csr?new LiveCheck(tool,Files.createTempDirectory(Paths.get(System.getProperty("java.io.tmpdir")),"repair-live-").toString(),new DummyBucketStatistics()):null;
        StateVec init=tool.getInitStates();Throwable primary=null;
        try {
            GpuCheckedAutoFrontier.init(1024,init.first().getVars().length,tool,
                GpuCheckedExecutionPlan.select(tool,init.size(),tool.getModelConfig().getCheckDeadlock(),csr),null,live);
            for(int i=0;i<init.size();i++)GpuCheckedAutoFrontier.appendInitial(init.elementAt(i));
            GpuCheckedAutoFrontier.finishInitial();long before=GpuCheckedAutoFrontier.stats()[3];
            long javaDepth=(Integer)GpuCurrentFrontierOracle.field(GpuTlaCheckedFrontier.class,"frontierDepth");
            boolean failed=false;try{GpuCheckedAutoFrontier.step();}catch(RuntimeException e){failed=true;System.out.println("REPAIR_EXPECTED "+e);}
            GpuSharedRuntimeChecks.need(failed,"injection did not execute");
            GpuSharedRuntimeChecks.need((Integer)GpuCurrentFrontierOracle.field(GpuTlaCheckedFrontier.class,"frontierDepth")==javaDepth,"Java published failed layer");
            long nativeDepth=GPUCheckedKernel.genericFrontierStats()[3];
            GpuSharedRuntimeChecks.need(nativeDepth==before+(kind.equals("after")?1:0),"native failure phase");
            GpuSharedRuntimeChecks.rejectContinuation(before);
            GpuSharedRuntimeChecks.need(GPUCheckedKernel.genericFrontierStats()[3]==nativeDepth,
                "continuation changed native publication");
            if(csr) {
                Object pipeline=GpuCurrentFrontierOracle.field(GpuTlaCheckedFrontier.class,"csrPipeline");
                GpuSharedRuntimeChecks.need(pipeline!=null,"async pipeline missing");
                GpuSharedRuntimeChecks.need(!((Thread)GpuCurrentFrontierOracle.field(pipeline,"consumer")).isAlive(),"consumer still accessing ring");
                GpuSharedRuntimeChecks.need(GpuCurrentFrontierOracle.field(pipeline,"submitted").equals(GpuCurrentFrontierOracle.field(pipeline,"completed")),"buffer not released");
            }
            System.out.println("REPAIR_FAILURE_PASS kind="+kind+" java_depth="+javaDepth+" native_depth="+nativeDepth);
        }catch(Exception|Error e){primary=e;throw e;}
        finally {
            AutoCloseable pipeline=(AutoCloseable)GpuCurrentFrontierOracle.field(GpuTlaCheckedFrontier.class,"csrPipeline");
            try{if(pipeline!=null)pipeline.close();}catch(Exception|Error cleanup){if(primary!=null)primary.addSuppressed(cleanup);}
            GPUCheckedKernel.genericFrontierInit(0,0,0,0,0,false,0,0,0,0,0,0,0,0,0,0,-1,0,-1,0,0L,null,null,false,false,false,false);
            if(live!=null)live.close();
        }
    }
}
