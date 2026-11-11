package tlc2.tool.gpu;

import java.nio.file.*;
import java.lang.reflect.*;
import java.util.*;
import tlc2.tool.*;
import tlc2.tool.impl.*;
import tlc2.tool.liveness.LiveCheck;
import tlc2.util.FP64;
import tlc2.util.SetOfStates;
import tlc2.util.statistics.DummyBucketStatistics;
import util.SimpleFilenameToStream;
import util.ToolIO;

/** Full accepted-value comparison; deliberately does not claim pre-visited trace coverage. */
public final class GpuCurrentFrontierOracle {
    static Object field(Object target, String name) throws Exception {
        Class<?> type = target instanceof Class ? (Class<?>) target : target.getClass();
        Field f = type.getDeclaredField(name); f.setAccessible(true);
        return f.get(target instanceof Class ? null : target);
    }
    static String node(String tag, Collection<String> children) {
        StringBuilder out=new StringBuilder(tag).append('[').append(children.size()).append(']');
        for(String child:children)out.append(child.length()).append(':').append(child);
        return out.toString();
    }
    static String value(tlc2.value.IValue input) {
        if(input instanceof tlc2.value.impl.IntValue)return "i:"+((tlc2.value.impl.IntValue)input).val;
        if(input instanceof tlc2.value.impl.BoolValue)return "b:"+((tlc2.value.impl.BoolValue)input).val;
        if(input instanceof tlc2.value.impl.ModelValue)return "m:"+((tlc2.value.impl.ModelValue)input).val;
        if(input instanceof tlc2.value.impl.StringValue)return node("str",Collections.singletonList(((tlc2.value.impl.StringValue)input).val.toString()));
        TreeMap<String,String> function=new TreeMap<>();
        if(input instanceof tlc2.value.impl.RecordValue) {
            tlc2.value.impl.RecordValue v=(tlc2.value.impl.RecordValue)input;
            for(int i=0;i<v.names.length;i++)function.put(node("str",Collections.singletonList(v.names[i].toString())),value(v.values[i]));
        } else if(input instanceof tlc2.value.impl.TupleValue) {
            tlc2.value.impl.TupleValue v=(tlc2.value.impl.TupleValue)input;
            for(int i=0;i<v.elems.length;i++)function.put("i:"+(i+1),value(v.elems[i]));
        } else if(input instanceof tlc2.value.impl.FcnRcdValue) {
            tlc2.value.impl.FcnRcdValue v=(tlc2.value.impl.FcnRcdValue)input;
            for(int i=0;i<v.values.length;i++)function.put(v.domain==null?"i:"+(v.intv.low+i):value(v.domain[i]),value(v.values[i]));
        } else if(input instanceof tlc2.value.impl.SetEnumValue) {
            tlc2.value.impl.SetEnumValue v=(tlc2.value.impl.SetEnumValue)input;
            TreeSet<String> members=new TreeSet<>();for(int i=0;i<v.elems.size();i++)members.add(value(v.elems.elementAt(i)));
            return node("set",members);
        } else if(input instanceof tlc2.value.impl.IntervalValue) {
            tlc2.value.impl.IntervalValue v=(tlc2.value.impl.IntervalValue)input;
            if((long)v.high-v.low>1048576)throw new IllegalArgumentException("oracle interval cap");
            TreeSet<String> members=new TreeSet<>();for(long i=v.low;i<=v.high;i++)members.add("i:"+i);
            return node("set",members);
        } else throw new IllegalArgumentException("unsupported oracle value "+input.getClass());
        List<String> pairs=new ArrayList<>();
        for(Map.Entry<String,String> p:function.entrySet())pairs.add(node("pair",Arrays.asList(p.getKey(),p.getValue())));
        return node("fcn",pairs);
    }
    static String plain(TLCState state) {
        TreeMap<String,String> variables=new TreeMap<>();
        for(tla2sany.semantic.OpDeclNode var:state.getVars())variables.put(var.getName().toString(),value(state.lookup(var.getName())));
        List<String> rows=new ArrayList<>();
        for(Map.Entry<String,String> v:variables.entrySet())rows.add(node("var",Arrays.asList(v.getKey(),v.getValue())));
        return node("state",rows);
    }
    static String orbit(FastTool tool,TLCState state) {
        String best=plain(state);
        if(tool.hasSymmetry()) for(tlc2.value.IMVPerm permutation:tool.getSymmetryPerms()) {
            TLCState p=TLCState.Empty.createEmpty();
            for(tla2sany.semantic.OpDeclNode var:state.getVars())
                p.bind(var.getName(),state.lookup(var.getName()).permute(permutation));
            String value=plain(p); if(value.compareTo(best)<0)best=value;
        }
        return best;
    }
    static void cpuDump(FastTool tool,Collection<TLCState> states,Path out,int depth)throws Exception {
        List<String> rows=new ArrayList<>();for(TLCState s:states)rows.add(orbit(tool,s));
        Collections.sort(rows);if(new HashSet<>(rows).size()!=rows.size())throw new AssertionError("duplicate identity");
        Files.write(out.resolve(String.format("accepted-%02d.states",depth)),rows);
    }
    static void gpuDump(FastTool tool,TLCState prototype,Path out,int depth)throws Exception {
        List<String> rows=new ArrayList<>();
        CheckedValueEncoder.EncodedSemanticState template=CheckedValueEncoder.encodeSemanticState(prototype);
        long[] prefix;
        if(field(GpuTlaCheckedFrontier.class,"cachedConstantHeap")==null) {
            // A single Init uses only the prototype heap; IR caching first occurs in step().
            prefix=template.heap;
        } else {
            Method prefixMethod=GpuTlaCheckedFrontier.class.getDeclaredMethod("fixedPrefixHeap");prefixMethod.setAccessible(true);
            prefix=(long[])prefixMethod.invoke(null);
        }
        for(Object batch:(Iterable<?>)field(GpuTlaCheckedFrontier.class,"gpuCurrentSegments")) {
            long[] dynamic=(long[])field(batch,"dynamicHeap");
            int[] roots=(int[])field(batch,"absoluteRoots"),desc=(int[])field(batch,"segmentDescriptors");
            for(int d=0;d<desc.length;d+=4) {
                long[] heap=Arrays.copyOf(prefix,prefix.length+desc[d+1]);
                System.arraycopy(dynamic,desc[d],heap,prefix.length,desc[d+1]);
                int end=desc[d+2]+desc[d+3];
                for(int offset=desc[d+2];offset<end;offset+=template.roots.length) {
                    TLCState s=CheckedValueEncoder.decodeSemanticState(template,heap,roots,offset,depth+TLCState.INIT_LEVEL);
                    rows.add(orbit(tool,s));
                }
            }
        }
        Collections.sort(rows);
        if(new HashSet<>(rows).size()!=rows.size())throw new AssertionError("duplicate GPU accepted identity");
        Files.write(out.resolve(String.format("accepted-%02d.states",depth)),rows);
    }
    public static void main(String[] args)throws Exception {
        if(args.length!=6)throw new IllegalArgumentException("cpu|gpu model module config depth output");
        int limit=Integer.parseInt(args[4]);if(limit<1||limit>12)throw new IllegalArgumentException("1..12");
        Path model=Paths.get(args[1]).toAbsolutePath(),out=Paths.get(args[5]);Files.createDirectories(out);
        FP64.Init(80);ToolIO.setUserDir(model.toString());
        FastTool tool=new FastTool("",args[2],args[3],new SimpleFilenameToStream(new String[]{model.toString()}),Tool.Mode.MC);
        LiveCheck live=tool.livenessIsTrue()?null:new LiveCheck(tool,Files.createDirectory(out.resolve("live")).toString(),new DummyBucketStatistics());
        boolean gpu=args[0].equals("gpu");Throwable primary=null;
        try {
            GpuModelWorkloadProbe.Initial initial=new GpuModelWorkloadProbe.Initial(4096);tool.getInitStates(initial);
            TLCState prototype=initial.states.get(0);
            GpuCheckedExecutionPlan plan=GpuCheckedExecutionPlan.select(tool,initial.states.size(),tool.getModelConfig().getCheckDeadlock(),live!=null);
            GpuCheckedTlaSuccessorIR ir=GpuCheckedTlaSuccessorCompiler.compileActions(tool,prototype,tool.getActions(),tool.getInvariants(),tool.getImpliedActions(),live,true);
            if(gpu) {
                GpuCheckedAutoFrontier.init(131072,prototype.getVars().length,tool,plan,null,live);
                for(TLCState s:initial.states){GpuModelWorkloadProbe.check(tool,s);GpuCheckedAutoFrontier.appendInitial(s);}
                GpuCheckedAutoFrontier.finishInitial();
                if(!"CHECKED_AUTO_UNIFIED".equals(GpuCheckedAutoFrontier.backendName()))throw new AssertionError("backend");
                gpuDump(tool,prototype,out,0);
                for(int d=1;d<=limit;d++){GpuCheckedAutoFrontier.step();gpuDump(tool,prototype,out,d);}
            }else {
                Map<Long,TLCState> frontier=new TreeMap<>();
                for(TLCState s:initial.states){GpuModelWorkloadProbe.check(tool,s);frontier.putIfAbsent(s.fingerPrint(tool),s);}
                Set<Long> visited=new HashSet<>(frontier.keySet());cpuDump(tool,frontier.values(),out,0);
                Set<Integer> device=new HashSet<>();for(int i:ir.invariantOrdinals())device.add(i);
                if(live!=null)for(TLCState s:frontier.values())live.addInitState(tool,s,s.fingerPrint(tool));
                for(int depth=1;depth<=limit;depth++) {
                    Map<Long,TLCState> next=new TreeMap<>();long generated=0;
                    for(TLCState source:frontier.values()) {
                        int sourceCount=0;SetOfStates successors=live==null?null:new SetOfStates(16);
                        for(Action action:tool.getActions()) {
                            StateVec states=tool.getNextStates(action,source);sourceCount+=states.size();
                            generated+=states.size();if(generated>1048576)throw new IllegalStateException("candidate cap");
                            for(int i=0;i<states.size();i++) {
                                TLCState s=states.elementAt(i);if(!tool.isGoodState(s))throw new AssertionError("incomplete");
                                boolean unseen=visited.add(s.fingerPrint(tool));
                                for(int n=0;n<tool.getInvariants().length;n++)if((unseen||device.contains(n))&&!tool.isValid(tool.getInvariants()[n],s))throw new AssertionError("invariant");
                                for(Action p:tool.getImpliedActions())if(!tool.isValid(p,source,s))throw new AssertionError("action");
                                if(unseen)next.put(s.fingerPrint(tool),s);if(successors!=null)successors.put(s);
                            }
                        }
                        if(sourceCount==0&&tool.getModelConfig().getCheckDeadlock())throw new AssertionError("deadlock");
                        if(successors!=null){successors.put(source);live.addNextStates(tool,new TLCState[]{source},new SetOfStates[]{successors});}
                    }
                    if(next.size()>131072||visited.size()>262144)throw new IllegalStateException("oracle state cap");
                    cpuDump(tool,next.values(),out,depth);frontier=next;
                }
            }
            System.out.println("ACCEPTED_VALUES_COMPLETE layers="+limit+" previsited_candidates=NOT_VALIDATED temporal_decision=NOT_REQUESTED");
        } catch(Exception|Error e){primary=e;throw e;}
        finally {
            try {
                if(gpu) {
                    AutoCloseable pipeline=(AutoCloseable)field(GpuTlaCheckedFrontier.class,"csrPipeline");if(pipeline!=null)pipeline.close();
                    GPUCheckedKernel.genericFrontierInit(0,0,0,0,0,false,0,0,0,0,0,0,0,0,0,0,-1,0,-1,0,0L,null,null,false,false,false,false);
                }
                if(live!=null)live.close();
            }catch(Exception|Error e){if(primary!=null)primary.addSuppressed(e);else throw e;}
        }
    }
}
