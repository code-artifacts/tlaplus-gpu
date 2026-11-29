package tlc2.tool.gpu;

import static org.junit.Assert.*;
import java.nio.file.*;
import java.util.*;
import org.junit.Test;
import org.junit.Assume;
import tlc2.tool.*;
import tlc2.tool.impl.*;
import tlc2.util.*;
import tlc2.value.impl.*;
import util.*;

/** CPU evaluator is the independent oracle for recursive GPU IR results. */
public class GpuCheckedRecursiveValueTest {
    static final String[] NAMES={"TailOK","FactOK","MutualOK","LazyOK","ValuesOK","LocalOK","QuantOK","ChooseOK","NextOK","NestedOK","TailLongOK","InstanceOK","ChainOK"};
    static FastTool tool() throws Exception {
        Path dir=Paths.get("gpu_generic_tests").toAbsolutePath();
        ToolIO.setUserDir(dir.toString()); FP64.Init(80);
        return new FastTool("","GGpuRecursiveValues","GGpuRecursiveValues",new SimpleFilenameToStream(new String[]{dir.toString()}),Tool.Mode.MC);
    }
    @Test public void compilesFiniteRecursiveFunctions() throws Exception {
        FastTool tool=tool(); TLCState initial=tool.getInitStates().first();
        for(String name:NAMES) {
            GpuCheckedTlaIR ir=GpuCheckedTlaIRCompiler.compile(tool,Context.Empty,initial.getVars(),tool.getSpecProcessor().getRootModule().getOpDef(name).getBody());
            assertTrue(name,ir.hasCalls()); assertTrue(name,ir.program().length<20000);
        }
        assertTrue(GpuCheckedTlaSuccessorCompiler.compileActions(tool,initial,tool.getActions()).exprProgram().length>0);
    }
    @Test public void deviceAgreesWithTlc() throws Exception {
        Assume.assumeTrue(Boolean.getBoolean("tlc.gpu.checked.test.device"));
        FastTool tool=tool(); TLCState initial=tool.getInitStates().first();
        for(String name:NAMES) GpuCheckedTlaIRCompiler.compile(tool,Context.Empty,initial.getVars(),tool.getSpecProcessor().getRootModule().getOpDef(name).getBody());
        initialize(tool, initial);
        for(String name:NAMES) {
            tla2sany.semantic.ExprNode body=tool.getSpecProcessor().getRootModule().getOpDef(name).getBody();
            GpuCheckedTlaIR ir=GpuCheckedTlaIRCompiler.compile(tool,Context.Empty,initial.getVars(),body);
            for(int a=0;a<4;a++) for(int b=0;b<4;b++) {
                TLCState s0=initial.copy(),s1=initial.copy();
                s0.bind(initial.getVars()[0].getName(),IntValue.gen(a));s1.bind(initial.getVars()[0].getName(),IntValue.gen(b));
                boolean expected=((BoolValue)tool.eval(body,Context.Empty,s0,s1,EvalControl.Clear)).val;
                GpuCheckedTlaIR.EvaluationInput in=ir.prepare(CheckedValueEncoder.encodeSemanticState(s0),CheckedValueEncoder.encodeSemanticState(s1));
                long[] result=GPUCheckedKernel.evalIR(in.program,in.heap,in.currentRoots,in.nextRoots);
                assertEquals(name+" "+a+"/"+b+" status",0,result[0]);assertEquals(name,expected?1:0,result[1]);
            }
        }
    }
    static void initialize(FastTool tool, TLCState initial) {
        System.setProperty("tlc.gpu.generic.execution.profile","checked-auto");
        System.setProperty("tlc.gpu.checked.semantic.backend","unified");
        System.setProperty("tlc.gpu.generic.frontier","gpu-segmented");
        System.setProperty("tlc.gpu.generic.max.states","1024");
        System.setProperty("tlc.gpu.generic.hash.capacity","8192");
        System.setProperty("tlc.gpu.generic.heap.extra.words","1048576");
        System.setProperty("tlc.gpu.generic.frontier.segment.max.states","1024");
        System.setProperty("tlc.gpu.generic.gpu.segment.accepted.max.states","4096");
        System.setProperty("tlc.gpu.generic.gpu.segment.output.max.states","1024");
        System.setProperty("tlc.gpu.generic.gpu.segment.output.heap.words","1048576");
        System.setProperty("tlc.gpu.generic.gpu.segment.share.capacity","4096");
        GpuCheckedAutoFrontier.init(1024,initial.getVars().length,tool,GpuCheckedExecutionPlan.select(tool,1,false,false),null,null);
        GpuCheckedAutoFrontier.appendInitial(initial);GpuCheckedAutoFrontier.finishInitial();
    }
    @Test public void rejectsMalformedCallPackages() {
        long[][] bad = {
            {GpuCheckedTlaIR.OP_CALL, Long.MAX_VALUE},
            {GpuCheckedTlaIR.OP_CALL, (1L<<32)|2L, GpuCheckedTlaIR.OP_RETURN, 0},
            {GpuCheckedTlaIR.OP_CALL, 4, GpuCheckedTlaIR.OP_RETURN, 0, GpuCheckedTlaIR.OP_FUNCTION, 2L<<32},
            {GpuCheckedTlaIR.OP_CALL, 6, GpuCheckedTlaIR.OP_THUNK, -2, GpuCheckedTlaIR.OP_RETURN, 0, GpuCheckedTlaIR.OP_FUNCTION, 1L<<32}
        };
        for (long[] code : bad) {
            try { new GpuCheckedTlaIR(code,new long[0],new String[0]); fail("malformed call package accepted"); }
            catch (IllegalArgumentException expected) { assertTrue(expected.getMessage().contains("IR")); }
        }
        assertFalse(new GpuCheckedTlaIR(new long[]{GpuCheckedTlaIR.OP_RETURN,0},new long[0],new String[0]).hasCalls());
    }
    @Test public void rejectsRecursiveActions() throws Exception {
        Path dir=Paths.get("gpu_generic_tests").toAbsolutePath();
        ToolIO.setUserDir(dir.toString()); FP64.Init(80);
        FastTool tool=new FastTool("","GGpuRecursiveUnsupported","GGpuRecursiveUnsupported",
                new SimpleFilenameToStream(new String[]{dir.toString()}),Tool.Mode.MC);
        TLCState initial=tool.getInitStates().first();
        try {
            GpuCheckedTlaSuccessorCompiler.compileActions(tool,initial,tool.getActions());
            fail("recursive generative action was accepted");
        } catch (UnsupportedOperationException expected) {
            assertTrue(expected.getMessage(),expected.getMessage().contains("recursive action relation"));
        }
    }
    @Test public void primedLazyFiltersFollowAssignments() throws Exception {
        Assume.assumeTrue(Boolean.getBoolean("tlc.gpu.checked.test.device"));
        Path dir=Paths.get("gpu_generic_tests").toAbsolutePath();
        ToolIO.setUserDir(dir.toString()); FP64.Init(80);
        FastTool tool=new FastTool("","GGpuPrimedLazyFilters","GGpuPrimedLazyFiltersPlain",
                new SimpleFilenameToStream(new String[]{dir.toString()}),Tool.Mode.MC);
        TLCState initial=tool.getInitStates().first();
        initialize(tool, initial);
        CheckedValueEncoder.EncodedSemanticState template=CheckedValueEncoder.encodeSemanticState(initial);
        for(String name:new String[]{"PlainNext","RecursiveNext"}) {
            Action action=new Action(tool.getSpecProcessor().getRootModule().getOpDef(name).getBody(),Context.Empty);
            GpuCheckedTlaSuccessorIR ir=GpuCheckedTlaSuccessorCompiler.compileActions(tool,initial,new Action[]{action});
            TLCState source=initial;
            for(int depth=0;depth<=3;depth++) {
                StateVec expected=tool.getNextStates(action,source);
                GpuCheckedTlaSuccessorIR.ExpansionInput in=ir.prepare(CheckedValueEncoder.encodeSemanticState(source),64);
                long[] raw=GPUCheckedKernel.expandSuccessors(in.branchTable,in.opTable,in.exprProgram,
                        in.exprStarts,in.exprLens,in.heap,in.currentRoots,64);
                assertEquals(name+" status",0,raw[0]); assertEquals(name+" capacity",0,raw[3]);
                int count=Math.toIntExact(raw[2]),vars=initial.getVars().length;
                int[] roots=Arrays.stream(raw,4+count,4+count+count*vars).mapToInt(Math::toIntExact).toArray();
                long[] heap=Arrays.copyOfRange(raw,5+count+count*vars,raw.length);
                java.util.Set<String> cpu=new TreeSet<>(),gpu=new TreeSet<>();
                for(int i=0;i<expected.size();i++)cpu.add(expected.elementAt(i).toString());
                for(int i=0;i<count;i++)gpu.add(CheckedValueEncoder.decodeSemanticState(template,heap,roots,i*vars,2).toString());
                assertEquals(name+" depth="+depth,cpu,gpu);
                if(expected.size()>0)source=expected.first();
            }
        }
    }
    @Test public void depthExhaustionIsAnError() throws Exception {
        Assume.assumeTrue(Boolean.getBoolean("tlc.gpu.checked.test.device"));
        FastTool tool=tool();TLCState initial=tool.getInitStates().first();
        initialize(tool, initial);
        GpuCheckedTlaIR ir=GpuCheckedTlaIRCompiler.compile(tool,Context.Empty,initial.getVars(),tool.getSpecProcessor().getRootModule().getOpDef("DeepOK").getBody());
        GpuCheckedTlaIR.EvaluationInput in=ir.prepare(CheckedValueEncoder.encodeSemanticState(initial),CheckedValueEncoder.encodeSemanticState(initial));
        long[] result=GPUCheckedKernel.evalIR(in.program,in.heap,in.currentRoots,in.nextRoots);
        assertEquals(GpuCheckedTlaIR.STATUS_CAPACITY_EXCEEDED,result[0]);
    }
    @Test public void batchDepthExhaustionAbortsFrontier() throws Exception {
        Assume.assumeTrue(Boolean.getBoolean("tlc.gpu.checked.test.device"));
        Path dir=Paths.get("gpu_generic_tests").toAbsolutePath();
        ToolIO.setUserDir(dir.toString()); FP64.Init(80);
        FastTool tool=new FastTool("","GGpuRecursiveCapacity","GGpuRecursiveCapacity",
                new SimpleFilenameToStream(new String[]{dir.toString()}),Tool.Mode.MC);
        TLCState initial=tool.getInitStates().first();
        assertEquals(2,tool.getNextStates(tool.getNextStateSpec(),initial).size());
        initialize(tool,initial);
        try {
            GpuCheckedAutoFrontier.step();
            fail("frame exhaustion allowed a successful frontier publication");
        } catch (RuntimeException expected) {
            assertTrue(expected.toString(),expected.getMessage().contains("status="));
        }
    }
    @Test public void standaloneIrPreservesFrontierStack() throws Exception {
        Assume.assumeTrue(Boolean.getBoolean("tlc.gpu.checked.test.device"));
        FastTool tool=tool(); TLCState initial=tool.getInitStates().first();
        initialize(tool,initial);
        long before=GPUCheckedKernel.semanticValidationIdentityConfig()[1];
        GpuCheckedTlaIR ir=GpuCheckedTlaIRCompiler.compile(tool,Context.Empty,initial.getVars(),
                tool.getSpecProcessor().getRootModule().getOpDef("TailOK").getBody());
        GpuCheckedTlaIR.EvaluationInput in=ir.prepare(CheckedValueEncoder.encodeSemanticState(initial),
                CheckedValueEncoder.encodeSemanticState(initial));
        assertEquals(0,GPUCheckedKernel.evalIR(in.program,in.heap,in.currentRoots,in.nextRoots)[0]);
        assertEquals("standalone validation lowered the configured frontier stack",before,
                GPUCheckedKernel.semanticValidationIdentityConfig()[1]);
    }
}
