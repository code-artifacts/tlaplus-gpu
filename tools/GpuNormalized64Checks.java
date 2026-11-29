package tlc2.tool.gpu;

import java.nio.*;
import java.nio.file.*;
import java.util.*;
import tlc2.tool.*;
import tlc2.tool.impl.FastTool;
import tlc2.value.impl.*;

/** Independent TLC-value event oracle. Does not read encoded tags when computing the expected hash. */
public final class GpuNormalized64Checks {
    static void need(boolean ok, String why) { if (!ok) throw new AssertionError(why); }
    static long mix(long x) {
        x = (x ^ (x >>> 30)) * 0xbf58476d1ce4e5b9L;
        x = (x ^ (x >>> 27)) * 0x94d049bb133111ebL;
        return x ^ (x >>> 31);
    }
    static void string(List<Long> words, String s) {
        words.add(3L); words.add((long)s.length());
        for (int i=0;i<s.length();i++) words.add((long)s.charAt(i));
    }
    static void value(List<Long> words, Value v, int depth) {
        need(depth <= 128, "oracle depth");
        if (v instanceof BoolValue) { words.add(1L); words.add(((BoolValue)v).val?1L:0L); return; }
        if (v instanceof IntValue) { words.add(2L); words.add(Integer.toUnsignedLong(((IntValue)v).val)); return; }
        if (v instanceof StringValue) { string(words,((StringValue)v).val.toString()); return; }
        if (v instanceof ModelValue) {
            words.add(4L); words.add((long)((ModelValue)v).type); string(words,((ModelValue)v).val.toString()); return;
        }
        if (v instanceof SetEnumValue || v instanceof IntervalValue) {
            List<Value> items = new ArrayList<>();
            if (v instanceof IntervalValue) {
                IntervalValue r=(IntervalValue)v;
                need((long)r.high-r.low<1048576,"oracle interval budget");
                for(long n=r.low;n<=r.high;n++) items.add(IntValue.gen((int)n));
            } else {
                SetEnumValue s=(SetEnumValue)v;
                for(int i=0;i<s.elems.size();i++)items.add(s.elems.elementAt(i));
            }
            items.sort((a,b)->a.compareTo(b));
            List<Value> unique=new ArrayList<>();
            for(Value x:items)if(unique.isEmpty()||!x.equals(unique.get(unique.size()-1)))unique.add(x);
            words.add(5L); words.add((long)unique.size());
            for(Value x:unique)value(words,x,depth+1);
            return;
        }
        List<Value[]> pairs=new ArrayList<>();
        if (v instanceof TupleValue) {
            Value[] a=((TupleValue)v).elems;
            for(int i=0;i<a.length;i++)pairs.add(new Value[]{IntValue.gen(i+1),a[i]});
        } else if(v instanceof RecordValue) {
            RecordValue r=(RecordValue)v;
            for(int i=0;i<r.names.length;i++)pairs.add(new Value[]{new StringValue(r.names[i]),r.values[i]});
        } else if(v instanceof FcnRcdValue) {
            FcnRcdValue f=(FcnRcdValue)v;
            for(int i=0;i<f.values.length;i++)pairs.add(new Value[]{f.domain==null?IntValue.gen(Math.toIntExact((long)f.intv.low+i)):f.domain[i],f.values[i]});
        } else throw new AssertionError("oracle unsupported " + v.getClass());
        pairs.sort((a,b)->a[0].compareTo(b[0]));
        for(int i=1;i<pairs.size();i++)need(!pairs.get(i-1)[0].equals(pairs.get(i)[0]),"duplicate domain");
        words.add(6L);words.add((long)pairs.size());
        for(Value[] p:pairs){value(words,p[0],depth+1);value(words,p[1],depth+1);}
    }
    static List<Long> events(TLCState state) {
        List<Long> words=new ArrayList<>();
        words.add(0x4e4f524d36345354L);words.add(1L);words.add((long)state.getVars().length);
        for(int i=0;i<state.getVars().length;i++){
            words.add(0xf0L);words.add((long)i);value(words,(Value)state.lookup(state.getVars()[i].getName()),0);
        }
        return words;
    }
    static long hash(List<Long> words) {
        long h=0x6a09e667f3bcc909L;
        for(long word:words)h=Long.rotateLeft(h^mix(word+0x9e3779b97f4a7c15L),27)*0x3c79ac492ba7b653L+0x1c69b3f74ac4ae35L;
        return mix(h^mix(words.size()));
    }
    static void invalid(GpuLegacy64Checks.Heap h, int root, String name) {
        boolean failed=false;
        try { GPUCheckedKernel.semanticValidationIdentity(h.array(),new long[]{root},1,false); }
        catch(IllegalStateException expected){failed=true;System.out.println("NORMALIZED_INVALID "+name+" "+expected);}
        need(failed,"invalid representation accepted: "+name);
    }
    public static void main(String[] args) throws Exception {
        GpuLegacy64Checks.Fixtures f=new GpuLegacy64Checks.Fixtures();
        GpuLegacy64Checks.Heap h=f.h;
        int one=h.object(2,0,1),zero=h.object(2,0,0);
        f.root("empty-tuple",h.object(4,0,0));f.root("empty-record",h.object(7,0,0));
        f.root("empty-function",h.object(6,0,0));f.equal("empty-tuple","empty-record");f.equal("empty-record","empty-function");
        f.root("empty-function-set-duplicates",h.object(5,3,0,f.roots.get("empty-tuple"),f.roots.get("empty-record"),f.roots.get("empty-function")));
        f.root("empty-function-set-single",h.object(5,1,0,f.roots.get("empty-function")));
        f.equal("empty-function-set-duplicates","empty-function-set-single");
        int n1=h.object(4,2,0,f.roots.get("set112"),f.roots.get("record"));
        int n2=h.object(6,2,1,1,2,f.roots.get("interval12"),f.roots.get("record-function"));
        f.root("nested-a",n1);f.root("nested-b",n2);f.equal("nested-a","nested-b");
        f.root("nested-set-duplicates",h.object(5,3,0,n1,n2,n1));
        f.root("nested-set-single",h.object(5,1,0,n2));f.equal("nested-set-duplicates","nested-set-single");
        f.root("negative-interval",h.object(8,0,0,-1,1));
        int minus=h.object(2,0,-1);
        f.root("negative-enum",h.object(5,3,0,one,zero,minus));f.equal("negative-interval","negative-enum");
        f.root("max-interval",h.object(8,0,0,Integer.MAX_VALUE,Integer.MAX_VALUE));
        f.root("max-enum",h.object(5,1,0,f.roots.get("int-max")));f.equal("max-interval","max-enum");
        f.root("min-interval",h.object(8,0,0,Integer.MIN_VALUE,Integer.MIN_VALUE));
        f.root("min-enum",h.object(5,1,0,f.roots.get("int-min")));f.equal("min-interval","min-enum");
        for(String s:new String[]{"","\u0000","\u0100","\u4e2d\u6587","\ud83d\ude80"}) {
            long id=CheckedValueEncoder.registerSemanticString(s);f.root("string-"+f.roots.size(),h.object(9,0,id,id));
        }
        int deep=one;for(int i=0;i<64;i++)deep=h.object(4,1,0,deep);f.root("depth64",deep);
        FastTool tool=GpuLegacy64Checks.tool("gpu_generic_tests","GGpuSharedChecks","GGpuSharedCapacity");
        TLCState init=tool.getInitStates().first();
        CheckedValueEncoder.EncodedSemanticState template=CheckedValueEncoder.encodeSemanticState(init);
        Throwable primary=null;
        try {
            GpuCheckedAutoFrontier.init(1024,1,tool,GpuCheckedExecutionPlan.select(tool,1,true,false),null,null);
            GpuCheckedAutoFrontier.appendInitial(init);GpuCheckedAutoFrontier.appendInitial(init);GpuCheckedAutoFrontier.finishInitial();
            need(GpuCheckedAutoFrontier.stats()[1]==1&&GpuCheckedAutoFrontier.stats()[2]==1,"duplicate Init");
            long[] config=GPUCheckedKernel.semanticValidationIdentityConfig();need(config[0]==2,"wrong active mode");
            System.out.println("NORMALIZED_ACTIVE_CONFIG "+Arrays.toString(config));
            System.out.println("NORMALIZED_CLASS_SOURCE "+GpuCheckedAutoFrontier.class.getProtectionDomain().getCodeSource().getLocation());
            for(String line:Files.readAllLines(Paths.get("/proc/self/maps")))if(line.contains("libtlc_gpu"))System.out.println("NORMALIZED_NATIVE_MAP "+line);
            Path out=Paths.get(args[0]);Files.createDirectories(out);
            long[] heap=h.array(),roots=f.roots.values().stream().mapToLong(Integer::longValue).toArray();
            long[] actual=GPUCheckedKernel.semanticValidationIdentity(heap,roots,1,false);
            need(Arrays.equals(actual,GPUCheckedKernel.semanticValidationIdentity(heap,roots,1,true)),"roots32 mismatch");
            Map<String,TLCState> states=new LinkedHashMap<>();Map<String,List<Long>> allEvents=new LinkedHashMap<>();
            List<String> records=new ArrayList<>();int i=0;
            long[] keys=new long[roots.length];
            for(String name:f.roots.keySet()) {
                TLCState s=CheckedValueEncoder.decodeSemanticState(template,heap,new int[]{f.roots.get(name)},0,1);
                states.put(name,s);List<Long> stream=events(s);allEvents.put(name,stream);
                long expected=hash(stream);need(actual[2*i]==expected&&actual[2*i+1]==0,"oracle "+name);
                keys[i]=expected;
                ByteBuffer binary=ByteBuffer.allocate(stream.size()*8).order(ByteOrder.LITTLE_ENDIAN);
                for(long word:stream)binary.putLong(word);Files.write(out.resolve(name+".events.le64"),binary.array());
                records.add(name+"\t"+Long.toUnsignedString(expected)+"\t"+GpuCurrentFrontierOracle.plain(s));i++;
            }
            int[] ids=GPUCheckedKernel.semanticValidationVisitedIds(keys,new long[keys.length]);
            need(Arrays.equals(ids,GPUCheckedKernel.semanticValidationVisitedIds(keys,new long[keys.length])),"repeated IDs");
            for(String[] pair:f.equal) {
                need(states.get(pair[0]).equals(states.get(pair[1])),"not TLC equal "+Arrays.toString(pair));
                need(allEvents.get(pair[0]).equals(allEvents.get(pair[1])),"event split "+Arrays.toString(pair));
                int a=new ArrayList<>(f.roots.keySet()).indexOf(pair[0]),b=new ArrayList<>(f.roots.keySet()).indexOf(pair[1]);
                need(ids[a]==ids[b],"identity split "+Arrays.toString(pair));
                System.out.println("NORMALIZED_EQUAL "+Arrays.toString(pair));
            }
            Files.write(out.resolve("normalized.tsv"),records);Files.write(out.resolve("heap.txt"),Arrays.toString(heap).getBytes("US-ASCII"));
            Files.write(out.resolve("roots.txt"),f.roots.toString().getBytes("US-ASCII"));
            Files.write(out.resolve("pairs.txt"),Arrays.toString(actual).getBytes("US-ASCII"));
            Files.write(out.resolve("ids.txt"),Arrays.toString(ids).getBytes("US-ASCII"));
            // Multiple variables have explicit ordinal boundaries, including empty containers.
            long[] multi={f.roots.get("empty-tuple"),f.roots.get("set12"),f.roots.get("set12"),f.roots.get("empty-tuple")};
            long[] pair=GPUCheckedKernel.semanticValidationIdentity(heap,multi,2,false);
            need(pair[0]!=pair[2]&&Arrays.equals(pair,GPUCheckedKernel.semanticValidationIdentity(heap,multi,2,true)),"variable boundaries");
            int[] special=GPUCheckedKernel.semanticValidationVisitedIds(new long[]{0,1,0,777,777},new long[5]);
            need(special[0]>0&&special[0]!=special[1]&&special[0]==special[2]&&special[3]==special[4],"zero/collision boundary");
            System.out.println("NORMALIZED_FORCED_COLLISION int-min/int-max assigned key=777 MERGED "+Arrays.toString(special));
            int bad=h.object(6,2,0,one,one,zero,one);invalid(h,bad,"duplicate function domain");
            bad=h.object(6,2,1,Integer.MAX_VALUE,Integer.MAX_VALUE,zero,one);invalid(h,bad,"overflowing interval shape");
            bad=h.object(6,0,99);invalid(h,bad,"invalid empty function kind");
            bad=h.object(8,0,0,Integer.MIN_VALUE,Integer.MAX_VALUE);invalid(h,bad,"interval cardinality overflow");
            bad=h.object(6,0,99);
            invalid(h,h.object(5,2,0,f.roots.get("empty-tuple"),bad),"invalid empty function hidden by set dedup");
            bad=h.object(6,0,1,1,1);
            invalid(h,h.object(5,2,0,f.roots.get("empty-record"),bad),"invalid interval function hidden by set dedup");
            int valid=h.object(8,0,0,1,1);bad=h.object(8,0,0,4294967297L,4294967297L);
            invalid(h,h.object(5,2,0,valid,bad),"out of range interval hidden by set dedup");
            System.setProperty(GpuCheckedIdentity.PROPERTY,"legacy64");
            need(Arrays.equals(actual,GPUCheckedKernel.semanticValidationIdentity(heap,roots,1,false)),"mode switched");
            boolean rejected=false;try{GPUCheckedKernel.semanticIdentityConfigure(1);}catch(RuntimeException e){rejected=true;}
            need(rejected,"native reconfiguration");
            need(GpuCheckedAutoFrontier.step()==2&&GpuCheckedAutoFrontier.step()==0,"Next/source identity mismatch");
            long depth=GpuCheckedAutoFrontier.stats()[3];need(GpuCheckedAutoFrontier.step()==0&&GpuCheckedAutoFrontier.stats()[3]==depth,"empty repeated commit");
            System.out.println("NORMALIZED_CHECK_PASS fixtures="+roots.length+" equal_pairs="+f.equal.size());
        } catch(Exception|Error e){primary=e;throw e;}
        finally {
            try {GPUCheckedKernel.genericFrontierInit(0,0,0,0,0,false,0,0,0,0,0,0,0,0,0,0,-1,0,-1,0,0L,null,null,false,false,false,false);}
            catch(Exception|Error e){if(primary!=null)primary.addSuppressed(e);else throw e;}
        }
    }
}
