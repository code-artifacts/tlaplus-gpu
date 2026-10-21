import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.charset.StandardCharsets;
import tlc2.tool.impl.FastTool;
import tlc2.tool.impl.Tool;
import tlc2.tool.gpu.GpuFiniteSafetyTlaSuccessorCompiler;
import tlc2.tool.gpu.GpuGenericTlaSuccessorIR;
import util.SimpleFilenameToStream;
import util.ToolIO;

/** Compile the safety program and export its mapping without exploring a BFS layer. */
public final class GpuSafetyActionMap {
    public static void main(String[] args) throws Exception {
        if (args.length != 4) throw new IllegalArgumentException("model-directory module config output-directory");
        ToolIO.setUserDir(args[0]);
        FastTool tool = new FastTool("", args[1], args[2],
                new SimpleFilenameToStream(new String[] {args[0]}), Tool.Mode.MC);
        GpuGenericTlaSuccessorIR ir = GpuFiniteSafetyTlaSuccessorCompiler.compileActions(
                tool, tool.getInitStates().first(), tool.getActions(), tool.getInvariants());
        Path output = Paths.get(args[3]);
        Files.createDirectories(output);
        write(output.resolve("branches.txt"), ir.branchTable());
        write(output.resolve("operations.txt"), ir.opTable());
        write(output.resolve("program.txt"), ir.exprProgram());
        write(output.resolve("starts.txt"), ir.exprStarts());
        write(output.resolve("lengths.txt"), ir.exprLens());
        write(output.resolve("constants.txt"), ir.constantHeap());
        System.out.println("Safety IR export: branches=" + ir.branchTable().length / 2
                + ", expressions=" + ir.exprStarts().length + ", directory=" + output);
    }

    private static void write(Path file, long[] values) throws Exception {
        StringBuilder text = new StringBuilder();
        for (long value : values) text.append(value).append('\n');
        Files.write(file, text.toString().getBytes(StandardCharsets.US_ASCII));
    }
}
