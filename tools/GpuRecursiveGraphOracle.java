package tlc2.tool.liveness;
import java.nio.file.*;
import java.util.*;
import java.lang.reflect.Field;
import tlc2.tool.*;
import tlc2.tool.impl.*;
import tlc2.tool.gpu.*;
import tlc2.util.*;
import tlc2.util.statistics.DummyBucketStatistics;
import tlc2.value.impl.Value;
import util.SimpleFilenameToStream;
import util.ToolIO;
/** Independent CPU quotient graph compared to the actual GPU canonical-ID CSR. */
public final class GpuRecursiveGraphOracle {
 static String view(FastTool t,TLCState s) {
  Value v=(Value)t.eval(t.getViewSpec(),Context.Empty,s);v.deepNormalize();return v.toString();
 }
 public static void main(String[] args)throws Exception {
  Path repo=Paths.get("").toAbsolutePath(),out=Paths.get(args[1]);Files.createDirectories(out);
  Path model=repo.resolve("gpu_generic_tests");ToolIO.setUserDir(model.toString());FP64.Init(80);
  FastTool t=new FastTool("",args.length>3?args[3]:"GGpuRecursiveValues",args[0].replaceFirst("\\.cfg$", ""),new SimpleFilenameToStream(new String[]{model.toString()}),Tool.Mode.MC);
  StateVec initial=t.getInitStates();Map<Long,TLCState> all=new LinkedHashMap<>();
  Deque<TLCState> q=new ArrayDeque<>();Set<String> expected=new TreeSet<>();Map<Long,String> values=new HashMap<>();
  for(int i=0;i<initial.size();i++){TLCState s=initial.elementAt(i);if(all.putIfAbsent(s.fingerPrint(t),s)==null)q.add(s);}
  while(!q.isEmpty()) {
   TLCState source=q.remove();String a=view(t,source);values.put(source.fingerPrint(t),a);expected.add(a+" -> "+a);
   for(Action action:t.getActions()) {StateVec next=t.getNextStates(action,source);
    for(int i=0;i<next.size();i++){TLCState target=next.elementAt(i);expected.add(a+" -> "+view(t,target));
     long fp=target.fingerPrint(t);if(all.putIfAbsent(fp,target)==null)q.add(target);}
   }
  }
  Files.createDirectories(out.resolve("live"));
  LiveCheck live=new LiveCheck(t,out.resolve("live").toString(),new DummyBucketStatistics());
  try {
   GpuCheckedAutoFrontier.init(1024,initial.first().getVars().length,t,GpuCheckedExecutionPlan.select(t,initial.size(),false,true),null,live);
   for(int i=0;i<initial.size();i++)GpuCheckedAutoFrontier.appendInitial(initial.elementAt(i));
   GpuCheckedAutoFrontier.finishInitial();
   while(GpuCheckedAutoFrontier.stats()[2]>0)GpuCheckedAutoFrontier.step();
   Field f=LiveCheck.class.getDeclaredField("gpuCsrGraph");f.setAccessible(true);GpuOffHeapCsrGraph graph=(GpuOffHeapCsrGraph)f.get(live);
   if(graph==null)throw new AssertionError("shared canonical CSR missing");
   Set<String> actual=new TreeSet<>();Set<Integer> ids=new HashSet<>();
   for(GpuOffHeapCsrGraph.Chunk chunk:graph.chunks()) for(int i=0;i<chunk.sourceCount();i++) {
    int id=chunk.sourceId(i);if(!ids.add(id))throw new AssertionError("duplicate source stable ID");
    String a=values.get(chunk.sourceFingerprint(i));if(a==null)throw new AssertionError("GPU-only VIEW source");
    if(chunk.hasSelfLoop(i))actual.add(a+" -> "+a);
    for(int e=chunk.edgeOffset(i);e<chunk.edgeOffset(i+1);e++) {
     GpuOffHeapCsrGraph.SourceRef target=graph.source(chunk.targetId(e));if(target==null)throw new AssertionError("unknown target stable ID");
     String b=values.get(target.chunk.sourceFingerprint(target.ordinal));if(b==null)throw new AssertionError("GPU-only VIEW target");
     actual.add(a+" -> "+b);
    }
   }
   Files.write(out.resolve("cpu-view-edges.txt"),expected);Files.write(out.resolve("gpu-view-edges.txt"),actual);
   if(!actual.equals(expected)||ids.size()!=all.size())throw new AssertionError("VIEW graph differs from TLC");
   int result=live.finalCheck(t);if(result!=(args.length>2?Integer.parseInt(args[2]):0))throw new AssertionError("liveness result "+result);
   System.out.println("RECURSIVE_GRAPH_ORACLE_PASS vertices="+ids.size()+" normalized_edges="+actual.size()+" canonical_ids=true liveness_result="+result+"");
  } finally {live.close();}
  // TLC's LiveCheck executor can retain idle workers after close in a standalone
  // diagnostic JVM. All oracle assertions and resource cleanup have completed.
  System.exit(0);
 }
}
