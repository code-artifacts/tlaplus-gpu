package tlc2.tool.gpu;

import static org.junit.Assert.*;
import java.nio.file.Path;
import org.junit.Test;
import tlc2.tool.impl.FastTool;
import tlc2.tool.impl.Tool;
import tlc2.util.Context;
import util.SimpleFilenameToStream;
import util.ToolIO;

/** Run in a separate JVM: TLC model tools share static variable/definition tables. */
public class GpuSafetyMultiPaxosTypePlanTest {
    @Test public void multiPaxosTypeOKCompilesWithBoundedDescriptors() {
        final Path model = AbstractGpuCheckedSimpleModelTest.findRepositoryRoot().resolve("experiment/simple/MultiPaxos-SMR");
        final String previous = ToolIO.getUserDir();
        try {
            ToolIO.setUserDir(model.toString());
            final FastTool tool = new FastTool("", "MultiPaxos_MC", "MultiPaxos_MC",
                    new SimpleFilenameToStream(new String[] {model.toString()}), Tool.Mode.MC);
            final tla2sany.semantic.OpDeclNode[] vars = tool.getInitStates().first().getVars();
            final tla2sany.semantic.OpDefNode type = tool.getSpecProcessor().getRootModule().getOpDef("TypeOK");
            final GpuGenericTlaIR baseline = GpuFiniteSafetyTlaIRCompiler.compileInvariant(
                    tool, Context.Empty, vars, type.getBody(), false);
            final GpuGenericTlaIR optimized = GpuFiniteSafetyTlaIRCompiler.compileInvariant(
                    tool, Context.Empty, vars, type.getBody(), true);
            assertTrue("remove repeated type-domain construction", optimized.program().length < baseline.program().length);
            assertTrue("do not enumerate nested function spaces", optimized.constantHeap().length < 10000);
            System.out.println("MultiPaxos TypeOK IR words: " + baseline.program().length + " -> " + optimized.program().length
                    + ", constantWords=" + optimized.constantHeap().length);
        } finally { ToolIO.setUserDir(previous); }
    }
}
