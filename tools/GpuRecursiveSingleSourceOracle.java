package tlc2.tool.gpu;
import java.nio.file.*;
import java.util.*;
import tlc2.tool.*;
import tlc2.tool.impl.*;
import tlc2.util.FP64;
import util.ToolIO;
import util.SimpleFilenameToStream;
/** Diagnostic for a saved complete source state; does not claim a full model run. */
public final class GpuRecursiveSingleSourceOracle {
 static long[] words(Path p)throws Exception {String s=Files.readString(p).trim();return Arrays.stream(s.substring(1,s.length()-1).split(",\\s*")).mapToLong(Long::parseLong).toArray();}
 public static void main(String[] args)throws Exception {
  Path model=Paths.get(args[0]),saved=Paths.get(args[2]),out=Paths.get(args[3]);Files.createDirectories(out);
  ToolIO.setUserDir(model.toString());FP64.Init(80);
  FastTool t=new FastTool("","MCNano",args[1],new SimpleFilenameToStream(new String[]{model.toString()}),Tool.Mode.MC);
  TLCState initial=t.getInitStates().first();
  GpuCheckedTlaSuccessorCompiler.compileActions(t,initial,t.getActions(),t.getInvariants(),t.getImpliedActions(),null,true);
  CheckedValueEncoder.EncodedSemanticState template=CheckedValueEncoder.encodeSemanticState(initial);
  int[] roots=Arrays.stream(words(saved.resolve("missing-source.roots"))).mapToInt(Math::toIntExact).toArray();
  TLCState source=CheckedValueEncoder.decodeSemanticState(template,words(saved.resolve("missing-source.heap")),roots,0,1);
  Map<String,TLCState> expected=new TreeMap<>();
  for(Action action:t.getActions()){StateVec next=t.getNextStates(action,source);for(int i=0;i<next.size();i++)expected.put(GpuRecursiveFrontierOracle.view(t,next.elementAt(i)),next.elementAt(i));}
  expected.remove(GpuRecursiveFrontierOracle.view(t,source));
  Action next=t.getNextStateSpec();GpuCheckedTlaIR predicate=null;
  try {predicate=GpuCheckedTlaIRCompiler.compile(t,next.con,source.getVars(),next.pred);System.out.println("Next predicate compiled");}
  catch(UnsupportedOperationException e){System.out.println("Next predicate oracle unavailable: "+e);}
  GpuCheckedAutoFrontier.init(131072,source.getVars().length,t,GpuCheckedExecutionPlan.select(t,1,true,false),null,null);
  GpuCheckedAutoFrontier.appendInitial(source);GpuCheckedAutoFrontier.finishInitial();GpuCheckedAutoFrontier.step();
  Set<String> actual=new TreeSet<>();for(TLCState s:GpuRecursiveFrontierOracle.frontier(source,1))actual.add(GpuRecursiveFrontierOracle.view(t,s));
  Files.write(out.resolve("expected.sha256"),expected.keySet());Files.write(out.resolve("actual.sha256"),actual);
  for(Map.Entry<String,TLCState> e:expected.entrySet())if(!actual.contains(e.getKey())) {
   System.out.println("MISSING "+e.getKey());Files.writeString(out.resolve("missing-"+e.getKey()+".txt"),e.getValue().toString());
   if(predicate!=null){GpuCheckedTlaIR.EvaluationInput in=predicate.prepare(CheckedValueEncoder.encodeSemanticState(source),CheckedValueEncoder.encodeSemanticState(e.getValue()));System.out.println("MISSING_NEXT_PREDICATE "+Arrays.toString(GPUCheckedKernel.evalIR(in.program,in.heap,in.currentRoots,in.nextRoots)));}
  }
  System.out.println("SINGLE_SOURCE_ORACLE expected="+expected.size()+" actual="+actual.size()+" equal="+actual.equals(expected.keySet()));
  if(!actual.equals(expected.keySet()))throw new AssertionError("GPU visited successors differ from CPU Next for saved source");
  GpuCheckedTlaSuccessorIR successorIR=GpuCheckedTlaSuccessorCompiler.compileActions(t,source,t.getActions());
  GpuCheckedTlaSuccessorIR.ExpansionInput expansion=successorIR.prepare(CheckedValueEncoder.encodeSemanticState(source),4096);
  long[] raw=GPUCheckedKernel.expandSuccessors(expansion.branchTable,expansion.opTable,expansion.exprProgram,expansion.exprStarts,expansion.exprLens,expansion.heap,expansion.currentRoots,4096);
  System.out.println("RAW_NEXT status="+raw[0]+" count="+raw[2]+" capacity_flag="+raw[3]);
  int count=Math.toIntExact(raw[2]),vars=source.getVars().length;
  int[] rawRoots=Arrays.stream(raw,4+count,4+count+count*vars).mapToInt(Math::toIntExact).toArray();
  long[] rawHeap=Arrays.copyOfRange(raw,5+count+count*vars,raw.length);Set<String> rawIds=new TreeSet<>();
  for(int i=0;i<count;i++)rawIds.add(GpuRecursiveFrontierOracle.view(t,CheckedValueEncoder.decodeSemanticState(template,rawHeap,rawRoots,i*vars,2)));
  rawIds.remove(GpuRecursiveFrontierOracle.view(t,source));
  System.out.println("RAW_NEXT_ORACLE expected="+expected.size()+" actual="+rawIds.size()+" equal="+rawIds.equals(expected.keySet()));
  if(raw[0]!=0||raw[3]!=0||!rawIds.equals(expected.keySet()))throw new AssertionError("Raw GPU Next differs from CPU Next for saved source");
  tla2sany.semantic.ModuleNode module=t.getSpecProcessor().getRootModule();
  tla2sany.semantic.OpDefNode marker=module.getOpDef("View");
  tlc2.value.impl.FcnRcdValue ledgers=(tlc2.value.impl.FcnRcdValue)source.lookup(util.UniqueString.uniqueStringOf("distributedLedger"));
  for(tla2sany.semantic.OpDefNode op:module.getOpDefs())if(op.getName().toString().endsWith("!ProcessBlock"))for(int n=0;n<ledgers.domain.length;n++) {
   Action action=new Action(op.getBody(),tlc2.util.Context.Empty.cons(op.getParams()[0],ledgers.domain[n]));
   StateVec cpu=t.getNextStates(action,source);Set<String> cpuIds=new TreeSet<>();for(int i=0;i<cpu.size();i++)cpuIds.add(GpuRecursiveFrontierOracle.view(t,cpu.elementAt(i)));
   GpuCheckedTlaSuccessorIR ir=GpuCheckedTlaSuccessorCompiler.compileActions(t,source,new Action[]{action});
   GpuCheckedTlaSuccessorIR.ExpansionInput in=ir.prepare(CheckedValueEncoder.encodeSemanticState(source),4096);
   long[] a=GPUCheckedKernel.expandSuccessors(in.branchTable,in.opTable,in.exprProgram,in.exprStarts,in.exprLens,in.heap,in.currentRoots,4096);
   int size=Math.toIntExact(a[2]);int[] rr=Arrays.stream(a,4+size,4+size+size*vars).mapToInt(Math::toIntExact).toArray();long[] hh=Arrays.copyOfRange(a,5+size+size*vars,a.length);Set<String> gpuIds=new TreeSet<>();
   for(int i=0;i<size;i++)gpuIds.add(GpuRecursiveFrontierOracle.view(t,CheckedValueEncoder.decodeSemanticState(template,hh,rr,i*vars,2)));
   System.out.println("PROCESS_ONLY node="+ledgers.domain[n]+" status="+a[0]+" cpu="+cpuIds.size()+" gpu="+gpuIds.size()+" equal="+cpuIds.equals(gpuIds));
   tla2sany.semantic.ExprNode body=op.getBody();tlc2.util.Context ctx=action.con;
   while(true) {
    if(body instanceof tla2sany.semantic.SubstInNode) {tla2sany.semantic.SubstInNode s=(tla2sany.semantic.SubstInNode)body;ctx=GpuCheckedTlaIRCompiler.withSubstitutions(ctx,s.getSubsts());body=s.getBody();continue;}
    if(body instanceof tla2sany.semantic.LetInNode){body=((tla2sany.semantic.LetInNode)body).getBody();continue;}
    tla2sany.semantic.OpApplNode app=(tla2sany.semantic.OpApplNode)body;
    if(app.getBdedQuantSymbolLists()!=null&&app.getBdedQuantSymbolLists().length>0)break;
    if(tlc2.tool.BuiltInOPs.getOpCode(app.getOperator().getName())==tlc2.tool.ToolGlobals.OPCODE_land||tlc2.tool.BuiltInOPs.getOpCode(app.getOperator().getName())==tlc2.tool.ToolGlobals.OPCODE_cl){body=(tla2sany.semantic.ExprNode)app.getArgs()[0];continue;}
    tla2sany.semantic.OpDefNode def=(tla2sany.semantic.OpDefNode)app.getOperator();ctx=t.getOpContext(def,app.getArgs(),ctx,true);body=def.getBody();
   }
   tla2sany.semantic.OpApplNode exists=(tla2sany.semantic.OpApplNode)body;
   tlc2.value.impl.FcnRcdValue received=(tlc2.value.impl.FcnRcdValue)source.lookup(util.UniqueString.uniqueStringOf("received"));
   tlc2.value.impl.SetEnumValue blocks=(tlc2.value.impl.SetEnumValue)received.values[n];
   for(int b=0;b<blocks.elems.size();b++) {
    Action concrete=new Action((tla2sany.semantic.ExprNode)exists.getArgs()[0],ctx.cons(exists.getBdedQuantSymbolLists()[0][0],blocks.elems.elementAt(b)));

    GpuCheckedTlaSuccessorIR ci=GpuCheckedTlaSuccessorCompiler.compileActions(t,source,new Action[]{concrete});GpuCheckedTlaSuccessorIR.ExpansionInput ee=ci.prepare(CheckedValueEncoder.encodeSemanticState(source),4096);
    long[] gg=GPUCheckedKernel.expandSuccessors(ee.branchTable,ee.opTable,ee.exprProgram,ee.exprStarts,ee.exprLens,ee.heap,ee.currentRoots,4096);
    System.out.println("PROCESS_CONCRETE node="+ledgers.domain[n]+" block="+b+" gpu="+gg[2]+" status="+gg[0]);
    tlc2.value.impl.RecordValue signed=(tlc2.value.impl.RecordValue)blocks.elems.elementAt(b);
    tlc2.value.impl.Value block=signed.select(new tlc2.value.impl.StringValue("block"));
    for(String name:new String[]{"HashOf","N!ValidateSendBlock"}) {
     tla2sany.semantic.OpDefNode probe=module.getOpDef(name);tlc2.util.Context c=tlc2.util.Context.Empty;
     if(probe.getParams().length==2)c=c.cons(probe.getParams()[0],ledgers.values[n]);
     c=c.cons(probe.getParams()[probe.getParams().length-1],block);
     tlc2.value.impl.Value val=(tlc2.value.impl.Value)t.eval(probe.getBody(),c,source,source,EvalControl.Clear);c=c.cons(marker,val);
     tla2sany.semantic.ExprNode equality=new tla2sany.semantic.OpApplNode(util.UniqueString.uniqueStringOf("="),new tla2sany.semantic.ExprOrOpArgNode[]{probe.getBody(),new tla2sany.semantic.OpApplNode(marker)},null,module);
     GpuCheckedTlaIR pi=GpuCheckedTlaIRCompiler.compile(t,c,source.getVars(),equality);GpuCheckedTlaIR.EvaluationInput ei=pi.prepare(CheckedValueEncoder.encodeSemanticState(source),CheckedValueEncoder.encodeSemanticState(source));
     System.out.println("PROCESS_VALUE_PROBE "+name+" node="+ledgers.domain[n]+" block="+b+" cpu="+val+" gpu_equals_cpu="+Arrays.toString(GPUCheckedKernel.evalIR(ei.program,ei.heap,ei.currentRoots,ei.nextRoots)));
     if(name.equals("HashOf"))for(int target=0;target<cpu.size();target++)if(cpu.elementAt(target).lookup(util.UniqueString.uniqueStringOf("lastHash")).equals(val)) {
      for(int oi=0;oi<ci.opTable().length;oi+=3) {
       int expr=Math.toIntExact(ci.opTable()[oi+2]);if(expr<0)continue;
       int first=Math.toIntExact(ci.exprStarts()[expr]),length=Math.toIntExact(ci.exprLens()[expr]);
       GpuCheckedTlaIR part=new GpuCheckedTlaIR(Arrays.copyOfRange(ci.exprProgram(),first,first+length),ci.constantHeap(),template.variableNames);
       GpuCheckedTlaIR.EvaluationInput pin=part.prepare(CheckedValueEncoder.encodeSemanticState(source),CheckedValueEncoder.encodeSemanticState(cpu.elementAt(target)));
       System.out.println("CONCRETE_EXPR node="+ledgers.domain[n]+" block="+b+" op="+ci.opTable()[oi]+" var="+ci.opTable()[oi+1]+" expr="+expr+" result="+Arrays.toString(GPUCheckedKernel.evalIR(pin.program,pin.heap,pin.currentRoots,pin.nextRoots)));
      }
     }
    }
   }
  }
  for(tla2sany.semantic.OpDefNode op:module.getOpDefs())if(op.getName().toString().endsWith("!PublicKeyOf")||op.getName().toString().endsWith("!BalanceAt")) {
   for(int node=0;node<ledgers.values.length;node++) {
    tlc2.value.impl.FcnRcdValue ledger=(tlc2.value.impl.FcnRcdValue)ledgers.values[node];
    for(int h=0;h<ledger.domain.length;h++) {
     if(ledger.values[h] instanceof tlc2.value.impl.ModelValue)continue;
     tlc2.util.Context context=tlc2.util.Context.Empty.cons(op.getParams()[0],ledger).cons(op.getParams()[1],ledger.domain[h]);
     tlc2.value.impl.Value value=(tlc2.value.impl.Value)t.eval(op.getBody(),context,source,source,EvalControl.Clear);
     context=context.cons(marker,value);
     tla2sany.semantic.ExprNode eq=new tla2sany.semantic.OpApplNode(util.UniqueString.uniqueStringOf("="),new tla2sany.semantic.ExprOrOpArgNode[]{op.getBody(),new tla2sany.semantic.OpApplNode(marker)},null,module);
     GpuCheckedTlaIR ir=GpuCheckedTlaIRCompiler.compile(t,context,source.getVars(),eq);
     GpuCheckedTlaIR.EvaluationInput in=ir.prepare(CheckedValueEncoder.encodeSemanticState(source),CheckedValueEncoder.encodeSemanticState(source));
     long[] answer=GPUCheckedKernel.evalIR(in.program,in.heap,in.currentRoots,in.nextRoots);
     System.out.println("RECURSIVE_VALUE_PROBE "+op.getName()+" node="+node+" hash="+ledger.domain[h]+" cpu="+value+" gpu_equals_cpu="+Arrays.toString(answer));
    }
   }
  }
 }
}
