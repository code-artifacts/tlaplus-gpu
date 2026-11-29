package tlc2.tool.gpu;
import java.nio.file.*;
import java.util.*;
import java.util.concurrent.*;
import tlc2.tool.*;
import tlc2.tool.impl.*;
import tlc2.util.FP64;
import tlc2.value.impl.*;
import util.*;
public class GpuSemanticStringRegistryChecks {
 static void require(boolean b){if(!b)throw new AssertionError();}
 public static void main(String[]args)throws Exception{
  FP64.Init(80);ToolIO.setUserDir("/root/tlaplus-gpu/gpu_generic_tests");
  FastTool tool=new FastTool("","GGpuRecursiveViewIgnored","GGpuRecursiveViewIgnored",new SimpleFilenameToStream(new String[]{"/root/tlaplus-gpu/gpu_generic_tests"}),Tool.Mode.MC);
  TLCState initial=tool.getInitStates().first();UniqueString variable=initial.getVars()[0].getName();
  String[] strings={"fieldA","z", "", "\u4e2d\u6587", "\uD83D\uDE03","Aa","BB"};
  for(String text:strings){long id=CheckedValueEncoder.registerSemanticString(text);require(id==CheckedValueEncoder.registerSemanticString(new String(text)));}
  ExecutorService pool=Executors.newFixedThreadPool(8);List<Future<?>> fs=new ArrayList<>();
  for(int i=0;i<32;i++)fs.add(pool.submit(()->{for(int n=0;n<1000;n++)for(String text:strings)require(CheckedValueEncoder.registerSemanticString(new String(text))==CheckedValueEncoder.stableStringId(text));}));
  for(Future<?>f:fs)f.get();pool.shutdown();
  for(String text:strings){
   UniqueString key=UniqueString.uniqueStringOf(text);
   Value value=new RecordValue(new UniqueString[]{key},new Value[]{new TupleValue(new Value[]{new StringValue(text),new RecordValue(new UniqueString[]{key},new Value[]{IntValue.gen(17)},false)})},false);
   TLCState state=initial.copy();state.bind(variable,value);CheckedValueEncoder.EncodedSemanticState encoded=CheckedValueEncoder.encodeSemanticState(state);
   TLCState decoded=CheckedValueEncoder.decodeSemanticState(encoded,encoded.heap,encoded.roots,0,1);
   require(value.equals(decoded.lookup(variable)));RecordValue record=(RecordValue)decoded.lookup(variable);require(record.names[0]==key);
   TLCState another=CheckedValueEncoder.decodeSemanticState(encoded,encoded.heap,encoded.roots,0,1);require(decoded.lookup(variable)!=another.lookup(variable));
   RecordValue a=(RecordValue)decoded.lookup(variable),b=(RecordValue)another.lookup(variable);require(a.values!=b.values);
  }
  CheckedValueEncoder.SemanticStringTable table=CheckedValueEncoder.semanticStringTable();
  for(int i=0;i<table.ids.length;i++){String text=new String(table.chars,table.offsets[i],table.offsets[i+1]-table.offsets[i]);require(table.ids[i]==CheckedValueEncoder.stableStringId(text));require(table.tokens[i]==UniqueString.uniqueStringOf(text).getTok());}
  java.lang.reflect.Field field=CheckedValueEncoder.class.getDeclaredField("SEMANTIC_STRINGS");field.setAccessible(true);Map map=(Map)field.get(null);
  String corrupt="registryForcedCollision";long id=CheckedValueEncoder.stableStringId(corrupt);map.put(id,UniqueString.uniqueStringOf("different"));
  try{CheckedValueEncoder.registerSemanticString(corrupt);throw new AssertionError("collision ignored");}catch(IllegalStateException expected){}finally{map.remove(id);}
  System.out.println("SEMANTIC_STRING_REGISTRY_CHECKS_COMPLETE concurrent_registration=true unicode=true tokens=true nested_roundtrip=true independent_values=true collision_rejected=true");
 }
}
