package tlc2.tool.gpu;

import java.nio.file.Path;
import java.nio.file.Paths;

import tlc2.tool.StateVec;
import tlc2.tool.TLCState;
import tlc2.tool.impl.FastTool;
import tlc2.tool.impl.Tool;
import tlc2.tool.liveness.LiveCheck;
import tlc2.tool.liveness.LiveExprNode;
import tlc2.util.statistics.DummyBucketStatistics;
import util.SimpleFilenameToStream;
import util.ToolIO;

/** Compile-only probe for an experiment/simple model and its small Next cfg. */
public final class CompileSimpleModelIR {
    private CompileSimpleModelIR() {
    }

    public static void main(final String[] args) throws Exception {
        if (args.length != 4) {
            throw new IllegalArgumentException(
                    "usage: <repo> <model-dir> <module> <probe-config>");
        }
        final Path repo = Paths.get(args[0]).toAbsolutePath();
        final Path modelDir = repo.resolve(args[1]).normalize();
        final Path probes = repo.resolve("gpu_support_probes");
        ToolIO.setUserDir(probes.toString());
        final FastTool tool = new FastTool("", args[2], args[3],
                new SimpleFilenameToStream(new String[] {
                        modelDir.toString(), probes.toString(), repo.toString() }),
                Tool.Mode.MC);
        final StateVec initial = tool.getInitStates();
        if (initial.isEmpty()) {
            throw new IllegalStateException("model has no initial state");
        }
        final TLCState prototype = initial.first();
        final CheckedValueEncoder.EncodedSemanticState encoded =
                CheckedValueEncoder.encodeSemanticState(prototype);
        final TLCState decoded = CheckedValueEncoder.decodeSemanticState(encoded,
                encoded.heap, encoded.roots, 0, prototype.getLevel());
        if (!prototype.equals(decoded)
                || prototype.fingerPrint(tool) != decoded.fingerPrint(tool)) {
            throw new IllegalStateException(
                    "initial semantic state failed encode/decode round trip");
        }
        final LiveCheck liveCheck = new LiveCheck(tool,
                System.getProperty("java.io.tmpdir"),
                new DummyBucketStatistics());
        try {
            if (Boolean.getBoolean("tlc.gpu.checked.probe.liveness")) {
                for (int checker = 0; checker < liveCheck.getNumChecker(); checker++) {
                    final LiveExprNode[] labels = liveCheck.getChecker(checker)
                            .getSolution().getCheckAction();
                    System.out.println("checker=" + checker + ", tableau="
                            + liveCheck.getChecker(checker).getSolution().hasTableau()
                            + ", actionLabels=" + labels.length);
                    for (int label = 0; label < labels.length; label++) {
                        System.out.println("  label=" + label + ", type="
                                + labels[label].getClass().getName() + ", expr="
                                + labels[label]);
                    }
                }
            }
            final GpuCheckedTlaSuccessorIR ir = GpuCheckedTlaSuccessorCompiler.compileActions(
                    tool, prototype, tool.getActions(), tool.getInvariants(),
                    tool.getImpliedActions(), liveCheck);
            System.out.println("model=" + args[2]
                    + ", initialStates=" + initial.size()
                    + ", actions=" + tool.getActions().length
                    + ", branches=" + ir.branchTable().length / 2
                    + ", expressions=" + ir.exprStarts().length
                    + ", gpuActionProperties=" + ir.actionPropertyOrdinals().length
                    + ", hostActionProperties=" + ir.hostActionPropertyOrdinals().length
                    + ", gpuLivenessActions=" + ir.livenessActionExprCount()
                    + ", compactLiveness=" + ir.supportsCompactLiveness()
                    + ", mode=" + (ir.isLegacyCompatible() ? "legacy" : "extended"));
        } finally {
            liveCheck.close();
        }
    }
}
