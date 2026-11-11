package tlc2.tool.gpu;

import java.io.*;
import java.nio.*;
import java.nio.channels.FileChannel;
import java.nio.file.*;
import java.util.*;
import tlc2.tool.*;
import tlc2.tool.impl.*;
import tlc2.util.FP64;
import tlc2.value.IMVPerm;
import tlc2.value.IValue;
import tlc2.value.impl.ModelValue;
import util.SimpleFilenameToStream;
import util.ToolIO;

/** Exact evaluator comparison of every record from an isolated production-Next trace. */
public final class GpuSharedCandidateOracle {
    static void require(boolean ok, String why) { if (!ok) throw new AssertionError(why); }
    static TLCState permute(TLCState state, int permutation, int[] map, int models) {
        IMVPerm p = new IMVPerm() {
            public IValue get(IValue v) { return ModelValue.mvs[map[permutation * models + ((ModelValue)v).index]]; }
            public void put(tlc2.value.IModelValue a, tlc2.value.IModelValue b) { throw new UnsupportedOperationException(); }
            public int size() { return models; }
            public IMVPerm compose(IMVPerm other) { throw new UnsupportedOperationException(); }
        };
        TLCState result = TLCState.Empty.createEmpty();
        for (tla2sany.semantic.OpDeclNode var : state.getVars())
            result.bind(var.getName(), state.lookup(var.getName()).permute(p));
        return result;
    }
    static int compare(TLCState a, TLCState b) {
        for (tla2sany.semantic.OpDeclNode var : a.getVars()) {
            int cmp = a.lookup(var.getName()).compareTo(b.lookup(var.getName()));
            if (cmp != 0) return cmp;
        }
        return 0;
    }
    static void identity(Map<String,Long> ids, Map<Long,String> reverse,
            String state, long id) {
        require(id > 0, "nonpositive ID");
        Long old = ids.putIfAbsent(state, id);
        require(old == null || old == id, "unstable ID");
        String other = reverse.putIfAbsent(id, state);
        require(other == null || other.equals(state), "reused ID");
    }
    public static void main(String[] args) throws Exception {
        require(args.length == 2, "depth output");
        int limit = Integer.parseInt(args[0]); require(limit > 0 && limit <= 12, "depth cap");
        Path out = Paths.get(args[1]); Files.createDirectories(out);
        Path model = Paths.get("experiment/simple/MultiPaxos-SMR").toAbsolutePath();
        FP64.Init(80); ToolIO.setUserDir(model.toString());
        FastTool tool = new FastTool("", "MultiPaxos_MC", "MultiPaxos_MC",
                new SimpleFilenameToStream(new String[]{model.toString()}), Tool.Mode.MC);
        require(tool.livenessIsTrue() && tool.getInvariants().length == 2
                && tool.hasSymmetry() && tool.getModelConfig().getCheckDeadlock(), "original contract");
        StateVec initial = tool.getInitStates(); TLCState prototype = initial.first();
        GpuCheckedTlaSuccessorIR ir = GpuCheckedTlaSuccessorCompiler.compileActions(tool,
                prototype, tool.getActions(), tool.getInvariants(), tool.getImpliedActions(), null, true);
        require(ir.branchTable()[0] != GpuCheckedTlaSuccessorIR.RELATION_PACKAGE_MAGIC, "legacy trace only");
        List<Integer> branchAction = new ArrayList<>();
        for (int a = 0; a < tool.getActions().length; a++) {
            GpuCheckedTlaSuccessorIR one = GpuCheckedTlaSuccessorCompiler.compileActions(tool,
                    prototype, new Action[]{tool.getActions()[a]}, new Action[0], new Action[0], null, true);
            require(one.branchTable()[0] != GpuCheckedTlaSuccessorIR.RELATION_PACKAGE_MAGIC, "action relation package");
            for (int b = 0; b < one.branchTable().length / 2; b++) branchAction.add(a);
        }
        require(branchAction.size() == ir.branchTable().length / 2, "branch action mapping");
        GpuCheckedExecutionPlan plan = GpuCheckedExecutionPlan.select(tool, initial.size(), true, false);
        CheckedValueEncoder.EncodedSemanticState template = CheckedValueEncoder.encodeSemanticState(prototype);
        GpuCheckedSemanticDescriptor descriptor = GpuCheckedSemanticDescriptor.select(tool, plan, ir, template, null);
        int[] permutations = descriptor.permutationMap();
        Map<String,Long> ids = new HashMap<>(); Map<Long,String> reverse = new HashMap<>();
        Set<String> visited = new HashSet<>(), expectedFrontier = new HashSet<>();
        for (int i = 0; i < initial.size(); i++) expectedFrontier.add(GpuCurrentFrontierOracle.orbit(tool, initial.elementAt(i)));
        visited.addAll(expectedFrontier);
        int sequence = 0;
        Throwable primary = null;
        try {
            GpuCheckedAutoFrontier.init(131072, template.roots.length, tool, plan, null, null);
            for (int i = 0; i < initial.size(); i++) { GpuModelWorkloadProbe.check(tool, initial.elementAt(i)); GpuCheckedAutoFrontier.appendInitial(initial.elementAt(i)); }
            GpuCheckedAutoFrontier.finishInitial();
            require("CHECKED_AUTO_UNIFIED".equals(GpuCheckedAutoFrontier.backendName()), "backend");
            for (int depth = 1; depth <= limit; depth++) {
                long[] before = GpuCheckedAutoFrontier.stats(); int accepted = GpuCheckedAutoFrontier.step();
                long[] after = GpuCheckedAutoFrontier.stats();
                Set<String> sources = new HashSet<>(), next = new HashSet<>();
                Map<String,Integer> insertions = new HashMap<>();
                long candidates = 0;
                Path cpuPath = out.resolve(String.format("cpu-%02d.records", depth));
                Path gpuPath = out.resolve(String.format("gpu-%02d.records", depth));
                try (BufferedWriter cpu = Files.newBufferedWriter(cpuPath); BufferedWriter gpu = Files.newBufferedWriter(gpuPath)) {
                    do {
                        Path path = Paths.get(System.getenv("TLC_SHARED_TRACE_DIR"), String.format("segment-%06d.bin", sequence));
                        require(Files.isRegularFile(path), "missing segment " + sequence);
                        try (FileChannel channel = FileChannel.open(path)) {
                            require(channel.size() >= 64 && channel.size() <= 536870912L, "snapshot budget");
                            ByteBuffer bytes = channel.map(FileChannel.MapMode.READ_ONLY, 0, channel.size()).order(ByteOrder.nativeOrder());
                            require(bytes.getLong() == 0x5348504149523031L, "trace magic");
                            int vars = Math.toIntExact(bytes.getLong()), words = Math.toIntExact(bytes.getLong());
                            int width = Math.toIntExact(bytes.getLong()), count = Math.toIntExact(bytes.getLong());
                            int base = Math.toIntExact(bytes.getLong()), sourceCount = Math.toIntExact(bytes.getLong());
                            require(bytes.getLong() == sequence++ && vars == template.roots.length
                                    && width == 8 + 2 * vars && count <= 131072
                                    && channel.size() == 64L + 8L * words + 8L * width * count, "trace shape/sequence");
                            long[] heap = new long[words]; for (int w = 0; w < words; w++) heap[w] = bytes.getLong();
                            Map<Integer,List<long[]>> records = new TreeMap<>();
                            for (int i = 0; i < count; i++) {
                                long[] record = new long[width]; for (int w = 0; w < width; w++) record[w] = bytes.getLong();
                                int source = Math.toIntExact(record[0]); require(source >= 0 && source < sourceCount, "source ordinal");
                                records.computeIfAbsent(source, k -> new ArrayList<>()).add(record);
                            }
                            require(records.size() == sourceCount, "source coverage/deadlock");
                            for (Map.Entry<Integer,List<long[]>> entry : records.entrySet()) {
                                List<long[]> rows = entry.getValue(); int[] roots = new int[vars];
                                for (int v = 0; v < vars; v++) roots[v] = Math.toIntExact(rows.get(0)[8 + v]);
                                TLCState source = CheckedValueEncoder.decodeSemanticState(template, heap, roots, 0, depth);
                                String sourceOrbit = GpuCurrentFrontierOracle.orbit(tool, source);
                                require(sources.add(sourceOrbit), "duplicate source identity");
                                identity(ids, reverse, sourceOrbit, rows.get(0)[7]);
                                Map<Integer,List<String>> actual = new TreeMap<>();
                                for (long[] row : rows) {
                                    for (int v = 0; v < vars; v++) require(roots[v] == row[8 + v], "source root mismatch");
                                    for (int v = 0; v < vars; v++) roots[v] = Math.toIntExact(row[8 + vars + v]);
                                    TLCState target = CheckedValueEncoder.decodeSemanticState(template, heap, roots, 0, depth + 1);
                                    int branch = Math.toIntExact(row[1]); require(branch >= 0 && branch < branchAction.size(), "branch");
                                    int a = branchAction.get(branch); String orbit = GpuCurrentFrontierOracle.orbit(tool, target);
                                    int best = 0; TLCState canonical = target;
                                    for (int p = 1; p < descriptor.permutationCount(); p++) {
                                        TLCState value = permute(target, p, permutations, descriptor.modelCount());
                                        if (compare(value, canonical) < 0) { canonical = value; best = p; }
                                    }
                                    require(row[2] == best, "canonical permutation mismatch");
                                    identity(ids, reverse, orbit, row[5]);
                                    require(row[6] == 0 || row[6] == 1, "insert flag");
                                    insertions.merge(orbit, (int)row[6], Integer::sum);
                                    if (!visited.contains(orbit)) next.add(orbit);
                                    actual.computeIfAbsent(a, k -> new ArrayList<>()).add(GpuCurrentFrontierOracle.plain(target));
                                    for (int v = 0; v < vars; v++) roots[v] = Math.toIntExact(row[8 + v]);
                                }
                                for (int a = 0; a < tool.getActions().length; a++) {
                                    StateVec expected = tool.getNextStates(tool.getActions()[a], source);
                                    List<String> values = new ArrayList<>();
                                    for (int i = 0; i < expected.size(); i++) {
                                        TLCState target = expected.elementAt(i); GpuModelWorkloadProbe.check(tool, target);
                                        values.add(GpuCurrentFrontierOracle.plain(target));
                                    }
                                    List<String> got = actual.getOrDefault(a, new ArrayList<>());
                                    Collections.sort(values); Collections.sort(got);
                                    require(values.equals(got), "candidate multiset depth=" + depth + " source=" + (base + entry.getKey()) + " action=" + a);
                                    for (String value : values) { cpu.write(sourceOrbit + "\t" + a + "\t" + value); cpu.newLine(); }
                                    for (String value : got) { gpu.write(sourceOrbit + "\t" + a + "\t" + value); gpu.newLine(); }
                                    candidates += values.size();
                                }
                            }
                        }
                    } while (sources.size() < before[2]);
                }
                require(sources.equals(expectedFrontier), "independent frontier coverage");
                for (Map.Entry<String,Integer> item : insertions.entrySet())
                    require(item.getValue() == (visited.contains(item.getKey()) ? 0 : 1), "accepted once");
                require(next.size() == accepted && candidates == after[0] - before[0]
                        && after[3] == depth && after[1] == visited.size() + next.size(), "layer stats");
                visited.addAll(next); expectedFrontier = next;
                System.out.printf("SHARED_EXACT_PASS depth=%d sources=%d candidates=%d accepted=%d identities=%d stable=%d%n",
                        depth, sources.size(), candidates, accepted, visited.size(), ids.size());
            }
            require(!Files.exists(Paths.get(System.getenv("TLC_SHARED_TRACE_DIR"), String.format("segment-%06d.bin", sequence))), "unexpected segment");
            System.out.println("SHARED_EXACT_COMPLETE full_model=false numeric_TLC_FP64_compat=SEPARATE_KNOWN_FAILURE");
        } catch (Exception|Error error) { primary = error; throw error; }
        finally {
            try { GPUCheckedKernel.genericFrontierInit(0,0,0,0,0,false,0,0,0,0,0,0,0,0,0,0,-1,0,-1,0,0L,null,null,false,false,false,false); }
            catch (Exception|Error cleanup) { if (primary != null) primary.addSuppressed(cleanup); else throw cleanup; }
        }
    }
}
