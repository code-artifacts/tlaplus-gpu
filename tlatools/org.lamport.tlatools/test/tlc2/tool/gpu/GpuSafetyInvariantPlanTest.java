package tlc2.tool.gpu;

import static org.junit.Assert.*;
import java.nio.file.Path;
import org.junit.Test;
import tlc2.tool.impl.FastTool;
import tlc2.tool.impl.Tool;
import tlc2.util.Context;
import util.SimpleFilenameToStream;
import util.ToolIO;

public class GpuSafetyInvariantPlanTest {
    private static int count(final GpuGenericTlaIR ir, final int opcode) {
        int count = 0;
        for (int i = 0; i < ir.program().length; i += 2) if (ir.program()[i] == opcode) count++;
        return count;
    }

    @Test public void hoistsConstantSchemasButKeepsDynamicRangesAndRestoresScope() {
        final Path probes = AbstractGpuCheckedSimpleModelTest.findRepositoryRoot().resolve("gpu_support_probes");
        final String previous = ToolIO.getUserDir();
        try {
            ToolIO.setUserDir(probes.toString());
            final FastTool tool = new FastTool("", "GpuSafetyInvariantDomains", "GpuSafetyInvariantDomains",
                    new SimpleFilenameToStream(new String[] {probes.toString()}), Tool.Mode.MC);
            final tla2sany.semantic.OpDeclNode[] vars = tool.getInitStates().first().getVars();
            for (String name : new String[] {"ConstantType", "FunctionType"}) {
                final tla2sany.semantic.OpDefNode expression = tool.getSpecProcessor().getRootModule().getOpDef(name);
                final GpuGenericTlaIR baseline = GpuFiniteSafetyTlaIRCompiler.compileInvariant(
                        tool, Context.Empty, vars, expression.getBody(), false);
                final GpuGenericTlaIR optimized = GpuFiniteSafetyTlaIRCompiler.compileInvariant(
                        tool, Context.Empty, vars, expression.getBody(), true);
                assertTrue("constant membership becomes one descriptor check", optimized.program().length < baseline.program().length);
                assertEquals(0, count(optimized, GpuGenericTlaIR.OP_RECORD_FIELD_MEMBER));
                assertEquals(1, count(optimized, GpuGenericTlaIR.OP_MEMBER));
                assertTrue("descriptors must remain bounded", optimized.constantHeap().length < 100);
                assertArrayEquals("ordinary compiler must retain original output", baseline.program(),
                        GpuFiniteSafetyTlaIRCompiler.compile(tool, Context.Empty, vars, expression.getBody()).program());
            }
            final tla2sany.semantic.OpDefNode dynamic = tool.getSpecProcessor().getRootModule().getOpDef("DynamicType");
            final GpuGenericTlaIR optimized = GpuFiniteSafetyTlaIRCompiler.compileInvariant(
                    tool, Context.Empty, vars, dynamic.getBody(), true);
            assertTrue("dynamic type bound must still read the state", count(optimized, GpuGenericTlaIR.OP_LOAD_VAR) >= 2);
            assertTrue("dynamic record check must not be replaced by a constant", count(optimized, GpuGenericTlaIR.OP_RECORD_FIELD_MEMBER) > 0);
            final tla2sany.semantic.OpDefNode local = tool.getSpecProcessor().getRootModule().getOpDef("LocalType");
            final GpuGenericTlaIR localIR = GpuFiniteSafetyTlaIRCompiler.compileInvariant(
                    tool, Context.Empty, vars, local.getBody(), true);
            assertTrue("bound formal parameter must retain dynamic membership", count(localIR, GpuGenericTlaIR.OP_RECORD_FIELD_MEMBER) > 0);
        } finally { ToolIO.setUserDir(previous); }
    }

}
