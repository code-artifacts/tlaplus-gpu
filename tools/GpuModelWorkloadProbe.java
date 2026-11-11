package tlc2.tool.gpu;

import java.nio.file.*;
import java.util.*;
import tlc2.tool.*;
import tlc2.tool.impl.*;
import tlc2.tool.liveness.LiveCheck;
import tlc2.util.FP64;
import tlc2.util.SetOfStates;
import tlc2.util.statistics.DummyBucketStatistics;
import util.SimpleFilenameToStream;
import util.ToolIO;

/** Finite original-configuration probe. A prefix never decides liveness. */
public final class GpuModelWorkloadProbe {
    static final class InitLimit extends RuntimeException { }
    static final class Initial implements IStateFunctor {
        final List<TLCState> states = new ArrayList<>();
        final int cap;
        Initial(int cap) { this.cap = cap; }
        public Object addElement(TLCState state) {
            if (states.size() == cap) throw new InitLimit();
            states.add(state.copy()); return this;
        }
        public boolean hasStates() { return !states.isEmpty(); }
    }
    static void check(FastTool tool, TLCState state) {
        if (!tool.isGoodState(state)) throw new IllegalStateException("incomplete state");
        for (Action a : tool.getInvariants()) if (!tool.isValid(a, state))
            throw new IllegalStateException("invariant " + a.getName());
    }
    public static void main(String[] args) throws Exception {
        if (args.length != 6) throw new IllegalArgumentException("probe|cpu|gpu model module config depth output");
        String mode = args[0]; int limit = Integer.parseInt(args[4]);
        if (limit < 1 || limit > 12) throw new IllegalArgumentException("finite depth 1..12");
        Path model = Paths.get(args[1]).toAbsolutePath(), out = Paths.get(args[5]);
        Files.createDirectories(out);
        FP64.Init(80); ToolIO.setUserDir(model.toString());
        FastTool tool = new FastTool("", args[2], args[3],
                new SimpleFilenameToStream(new String[]{model.toString()}), Tool.Mode.MC);
        LiveCheck live = tool.livenessIsTrue() ? null : new LiveCheck(tool,
                Files.createDirectory(out.resolve("live")).toString(), new DummyBucketStatistics());
        Throwable primary = null;
        boolean gpu = mode.equals("gpu");
        try {
            Initial initial = new Initial(mode.equals("probe") ? 1 : 4096);
            boolean initComplete = true;
            try { tool.getInitStates(initial); } catch (InitLimit cap) { initComplete = false; }
            if (initial.states.isEmpty()) throw new IllegalStateException("no initial state");
            TLCState prototype = initial.states.get(0);
            GpuCheckedExecutionPlan plan = GpuCheckedExecutionPlan.select(tool,
                    initComplete ? initial.states.size() : 4097, tool.getModelConfig().getCheckDeadlock(), live != null);
            GpuCheckedTlaSuccessorIR ir = GpuCheckedTlaSuccessorCompiler.compileActions(tool, prototype,
                    tool.getActions(), tool.getInvariants(), tool.getImpliedActions(), live, true);
            CheckedValueEncoder.EncodedSemanticState encoded = CheckedValueEncoder.encodeSemanticState(prototype);
            GpuCheckedSemanticDescriptor descriptor = GpuCheckedSemanticDescriptor.select(tool, plan, ir, encoded, live);
            System.out.printf("WORKLOAD_CONTRACT invariants=%d actions=%d action_properties=%d symmetry=%s deadlock=%s temporal=%s init_complete=%s collected_init=%d prototype_bytes=%d branches=%d ops=%d expr_words=%d constants=%d permutations=%d gpu_invariants=%s host_invariants=%s gpu_labels=%s compact_live=%s%n",
                    tool.getInvariants().length, tool.getActions().length, tool.getImpliedActions().length,
                    tool.hasSymmetry(), tool.getModelConfig().getCheckDeadlock(), live != null,
                    initComplete, initial.states.size(), encoded.heap.length*8L+encoded.roots.length*4L,
                    ir.branchTable().length, ir.opTable().length, ir.exprProgram().length, ir.constantHeap().length,
                    descriptor.permutationCount(), Arrays.toString(ir.invariantOrdinals()),
                    Arrays.toString(descriptor.hostInvariantOrdinals()), ir.hasGpuLivenessActionLabels(), ir.supportsCompactLiveness());
            System.out.println("WORKLOAD_DESCRIPTOR enabled=" + descriptor.enabled());
            if (!descriptor.enabled()) throw new UnsupportedOperationException(descriptor.fallbackReason());
            if (mode.equals("probe")) return;
            if (!initComplete) throw new IllegalStateException("INIT_DIAGNOSTIC_BUDGET_4096 no prefix run permitted");
            if (tool.hasStateOrActionConstraints() || tool.getViewSpec() != null)
                throw new UnsupportedOperationException("constraints/VIEW unsupported by finite driver");
            if (gpu) {
                GpuCheckedAutoFrontier.init(131072, encoded.roots.length, tool, plan, null, live);
                for (TLCState state : initial.states) { check(tool, state); GpuCheckedAutoFrontier.appendInitial(state); }
                GpuCheckedAutoFrontier.finishInitial();
                if (!GpuCheckedAutoFrontier.backendName().equals("CHECKED_AUTO_UNIFIED")) throw new AssertionError("backend");
                System.out.println("WORKLOAD_BACKEND CHECKED_AUTO_UNIFIED");
                for (int depth=1; depth<=limit; depth++) {
                    long[] before=GpuCheckedAutoFrontier.stats(); if(before[2]==0) break;
                    long begin=System.nanoTime(); int accepted=GpuCheckedAutoFrontier.step();
                    long[] after=GpuCheckedAutoFrontier.stats();
                    System.out.printf("WORKLOAD_LAYER depth=%d sources=%d generated=%d accepted=%d distinct=%d wall_ms=%.6f%n",
                            depth,before[2],after[0]-before[0],accepted,after[1],(System.nanoTime()-begin)/1e6);
                    if(accepted==0) break;
                }
            } else if (mode.equals("cpu")) {
                Map<Long,TLCState> frontier=new TreeMap<>();
                for(TLCState state:initial.states) { check(tool,state); frontier.putIfAbsent(state.fingerPrint(tool),state); }
                Set<Long> visited=new TreeSet<>(frontier.keySet());
                if(live!=null) for(TLCState state:frontier.values()) live.addInitState(tool,state,state.fingerPrint(tool));
                Set<Integer> device=new HashSet<>(); for(int n:ir.invariantOrdinals())device.add(n);
                boolean profile=Boolean.getBoolean("tlc.workload.profile");
                for(int depth=1;depth<=limit&&!frontier.isEmpty();depth++) {
                    long begin=System.nanoTime(), generated=0; Map<Long,TLCState> next=new TreeMap<>();
                    List<String> rows=new ArrayList<>();
                    for(TLCState source:frontier.values()) {
                        long count=0,bytes=0; SetOfStates successors=live==null?null:new SetOfStates(16);
                        for(int action=0;action<tool.getActions().length;action++) {
                            StateVec states=tool.getNextStates(tool.getActions()[action],source);
                            count+=states.size(); generated+=states.size();
                            if(generated>1048576)throw new IllegalStateException("CANDIDATE_BUDGET");
                            for(int i=0;i<states.size();i++) {
                                TLCState state=states.elementAt(i);
                                if(!tool.isGoodState(state))throw new AssertionError("incomplete state");
                                boolean unseen=visited.add(state.fingerPrint(tool));
                                for(int inv=0;inv<tool.getInvariants().length;inv++)
                                    if((unseen||device.contains(inv))&&!tool.isValid(tool.getInvariants()[inv],state))
                                        throw new AssertionError("invariant");
                                for(Action p:tool.getImpliedActions())if(!tool.isValid(p,source,state))throw new AssertionError("action property");
                                if(successors!=null)successors.put(state);
                                if(unseen)next.put(state.fingerPrint(tool),state);
                                if(profile)bytes+=CheckedValueEncoder.encodeSemanticState(state).heap.length*8L;
                            }
                        }
                        if(count==0&&tool.getModelConfig().getCheckDeadlock())throw new AssertionError("deadlock");
                        if(successors!=null) { successors.put(source); live.addNextStates(tool,new TLCState[]{source},new SetOfStates[]{successors}); }
                        if(profile)rows.add(String.format("%016x\t%d\t%d",source.fingerPrint(tool),count,bytes));
                    }
                    if(next.size()>131072||visited.size()>262144)throw new IllegalStateException("CPU_STATE_BUDGET");
                    System.out.printf("WORKLOAD_LAYER depth=%d sources=%d generated=%d accepted=%d distinct=%d wall_ms=%.6f%n",
                            depth,frontier.size(),generated,next.size(),visited.size(),(System.nanoTime()-begin)/1e6);
                    if(profile)Files.write(out.resolve("sources-"+depth+".tsv"),rows);
                    frontier=next;
                }
            } else throw new IllegalArgumentException(mode);
            System.out.println("WORKLOAD_BOUNDED_COMPLETE temporal_decision=NOT_REQUESTED full_model=false");
        } catch(Exception|Error failure) {
            primary=failure; if(gpu)GpuCheckedSemanticRuntime.fail("workload probe: "+failure); throw failure;
        } finally {
            try {
                if(gpu) {
                    java.lang.reflect.Field field = GpuTlaCheckedFrontier.class.getDeclaredField("csrPipeline");
                    field.setAccessible(true);
                    AutoCloseable pipeline = (AutoCloseable) field.get(null);
                    if (pipeline != null) pipeline.close();
                    GPUCheckedKernel.genericFrontierInit(0, 0, 0, 0, 0, false,
                            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 0, -1, 0,
                            0L, null, null, false, false, false, false);
                    System.out.println("WORKLOAD_NATIVE_CLEANUP_COMPLETE");
                }
                if(live!=null)live.close();
                if(gpu) { GpuCheckedSemanticRuntime.reset(); GpuCheckedNativeBackend.select(false); }
            } catch(Exception|Error cleanup) { if(primary!=null)primary.addSuppressed(cleanup);else throw cleanup; }
        }
    }
}
