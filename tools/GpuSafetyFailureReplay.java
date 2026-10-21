import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Paths;
import java.nio.file.StandardOpenOption;
import java.util.Arrays;
import tlc2.tool.Action;
import tlc2.tool.StateVec;
import tlc2.tool.TLCState;
import tlc2.tool.impl.FastTool;
import tlc2.tool.impl.Tool;
import tlc2.tool.gpu.GenericCheckedValueEncoder;
import tlc2.tool.gpu.GpuFiniteSafetyTlaSuccessorCompiler;
import tlc2.tool.gpu.GpuGenericTlaSuccessorIR;
import util.SimpleFilenameToStream;
import util.ToolIO;

/** Replay one saved source with CPU TLC; no visited set, CUDA or BFS is started. */
public final class GpuSafetyFailureReplay {
    private static final int HEADER = 48, RECORD = 3632;

    public static void main(String[] args) throws Exception {
        if (args.length != 4) throw new IllegalArgumentException("model-directory module config artifact-or--self-test");
        ToolIO.setUserDir(args[0]);
        FastTool tool = new FastTool("", args[1], args[2],
                new SimpleFilenameToStream(new String[] {args[0]}), Tool.Mode.MC);
        TLCState initial = tool.getInitStates().first();
        GpuGenericTlaSuccessorIR ir = GpuFiniteSafetyTlaSuccessorCompiler.compileActions(
                tool, initial, tool.getActions(), tool.getInvariants());
        GenericCheckedValueEncoder.EncodedSemanticState template = GenericCheckedValueEncoder.encodeSemanticState(initial);
        ByteBuffer data;
        if (args[3].equals("--self-test")) {
            data = fixture(template, ir);
        } else {
            try (FileChannel file = FileChannel.open(Paths.get(args[3]), StandardOpenOption.READ)) {
                data = file.map(FileChannel.MapMode.READ_ONLY, 0, file.size()).order(ByteOrder.LITTLE_ENDIAN);
            }
        }
        TLCState source = decode(data, template, ir);
        System.out.println("CPU safety source replay:\n" + source);
        long generated = 0;
        for (int ordinal = 0; ordinal < tool.getActions().length; ordinal++) {
            Action action = tool.getActions()[ordinal];
            System.out.println("CPU replay action=" + ordinal + ", location=" + action.getLocation());
            StateVec successors = tool.getNextStates(action, source);
            generated += successors.size();
            for (int i = 0; i < successors.size(); i++) {
                TLCState next = successors.elementAt(i);
                if (!tool.isGoodState(next)) throw new IllegalStateException("CPU produced an incomplete successor");
                for (int p = 0; p < tool.getInvariants().length; p++) {
                    if (!tool.isValid(tool.getInvariants()[p], next))
                        throw new IllegalStateException("CPU invariant " + p + " violated by:\n" + next);
                }
            }
        }
        System.out.println("CPU source replay completed: generated=" + generated
                + ", invariants=" + tool.getInvariants().length + ", visited=unused, BFS=unused.");
        System.out.println("This single-source result does not prove that GPU candidate bindings or state updates are correct.");
    }

    private static TLCState decode(ByteBuffer data,
            GenericCheckedValueEncoder.EncodedSemanticState template, GpuGenericTlaSuccessorIR ir) {
        if (data.remaining() < HEADER + RECORD || data.getLong(0) != 0x544c435341464531L
                || data.getInt(8) != 2 || data.getInt(12) != RECORD)
            throw new IllegalArgumentException("version-2 failure artifact required");
        long words = data.getLong(16), programWords = data.getLong(24), expressions = data.getLong(32);
        if (words < 0 || words > Integer.MAX_VALUE || programWords != ir.exprProgram().length
                || expressions != ir.exprStarts().length
                || HEADER + RECORD + 8L * (words + programWords + 2L * expressions) != data.limit())
            throw new IllegalArgumentException("artifact dimensions or compiler program changed");
        int vars = data.getInt(HEADER + 9 * 4);
        if (vars != template.variableNames.length || vars > 128 || data.getInt(HEADER) != 1)
            throw new IllegalArgumentException("artifact variable order/count or publication invalid");
        int[] roots = new int[vars];
        for (int i = 0; i < vars; i++) roots[i] = Math.toIntExact(data.getLong(HEADER + 48 + 8 * (320 + i)));
        data.position(HEADER + RECORD);
        long[] heap = read(data, (int) words), program = read(data, (int) programWords);
        long[] starts = read(data, (int) expressions), lengths = read(data, (int) expressions);
        if (!Arrays.equals(starts, ir.exprStarts()) || !Arrays.equals(lengths, ir.exprLens()))
            throw new IllegalArgumentException("IR expression layout changed; use the original compiler/options");
        long constantBase = -1;
        for (int pc = 0; pc < program.length; pc += 2) {
            if (program[pc] != ir.exprProgram()[pc]) throw new IllegalArgumentException("IR opcode changed");
            long delta = program[pc + 1] - ir.exprProgram()[pc + 1];
            if (program[pc] == 1) {
                if (constantBase == -1) constantBase = delta;
                if (delta < 0 || constantBase != delta) throw new IllegalArgumentException("IR constants changed");
            } else if (delta != 0) throw new IllegalArgumentException("IR operand changed");
        }
        if (ir.constantHeap().length > 0) {
            if (constantBase < 0 || constantBase > heap.length - ir.constantHeap().length)
                throw new IllegalArgumentException("constant heap base outside artifact");
            long[] expected = GenericCheckedValueEncoder.rebasedSemanticHeap(ir.constantHeap(), Math.toIntExact(constantBase));
            for (int i = 0; i < expected.length; i++)
                if (heap[(int) constantBase + i] != expected[i])
                    throw new IllegalArgumentException("model/compiler constants changed");
        }
        return GenericCheckedValueEncoder.decodeSemanticState(template, heap, roots, 0, TLCState.INIT_LEVEL);
    }

    private static long[] read(ByteBuffer data, int count) {
        long[] values = new long[count];
        for (int i = 0; i < count; i++) values[i] = data.getLong();
        return values;
    }

    private static ByteBuffer fixture(GenericCheckedValueEncoder.EncodedSemanticState state, GpuGenericTlaSuccessorIR ir) {
        long[] heap = Arrays.copyOf(state.heap, state.heap.length + ir.constantHeap().length);
        GenericCheckedValueEncoder.copySemanticHeap(ir.constantHeap(), heap, state.heap.length);
        long[] program = ir.exprProgram().clone();
        for (int pc = 0; pc < program.length; pc += 2) if (program[pc] == 1) program[pc + 1] += state.heap.length;
        ByteBuffer data = ByteBuffer.allocate(HEADER + RECORD + 8 * (heap.length
                + ir.exprProgram().length + 2 * ir.exprStarts().length)).order(ByteOrder.LITTLE_ENDIAN);
        data.putLong(0x544c435341464531L).putInt(2).putInt(RECORD).putLong(heap.length)
                .putLong(ir.exprProgram().length).putLong(ir.exprStarts().length).putLong(0);
        data.putInt(HEADER, 1).putInt(HEADER + 9 * 4, state.variableNames.length);
        for (int i = 0; i < state.roots.length; i++) data.putLong(HEADER + 48 + 8 * (320 + i), state.roots[i]);
        data.position(HEADER + RECORD);
        for (long[] values : new long[][] {heap, program, ir.exprStarts(), ir.exprLens()})
            for (long value : values) data.putLong(value);
        data.position(0);
        return data;
    }
}
