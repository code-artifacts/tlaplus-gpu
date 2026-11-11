package tlc2.tool.gpu;

import java.io.*;
import java.lang.reflect.*;
import java.nio.file.*;
import java.security.MessageDigest;
import java.util.*;
import tlc2.tool.*;
import tlc2.tool.impl.*;
import tlc2.util.FP64;
import tlc2.value.IValue;
import tlc2.value.impl.*;
import util.*;

/** CPU-evaluated, stratified candidates for isolated canonical helper replay. */
public final class GpuModelCanonicalFixture {
    static String key(TLCState state){return CheckedValueEncoder.encodeSemanticState(state).variableNames.length+":"+state.toString();}
    static String sha(String text)throws Exception{
        StringBuilder s=new StringBuilder();for(byte b:MessageDigest.getInstance("SHA-256").digest(text.getBytes("UTF-8")))s.append(String.format("%02x",b&255));return s.toString();
    }
    static void text(DataOutputStream out,String value)throws Exception{byte[] b=value.getBytes("UTF-8");out.writeInt(b.length);out.write(b);}
    static final class Sample {String id,source,target;TLCState state;int action,branch;long bytes;}
    static final class Group {List<Sample> samples=new ArrayList<>();long[] heap;List<long[]> roots=new ArrayList<>();}
    static int shape(IValue v,int depth,Map<String,Long> types){
        if(depth>128)throw new IllegalStateException("depth");
        types.merge(v.getClass().getSimpleName(),1L,Long::sum);int max=depth;
        List<IValue> children=new ArrayList<>();
        if(v instanceof SetEnumValue){SetEnumValue s=(SetEnumValue)v;for(int i=0;i<s.elems.size();i++)children.add(s.elems.elementAt(i));}
        if(v instanceof TupleValue)Collections.addAll(children,((TupleValue)v).elems);
        if(v instanceof RecordValue)Collections.addAll(children,((RecordValue)v).values);
        if(v instanceof FcnRcdValue){FcnRcdValue f=(FcnRcdValue)v;if(f.domain!=null)Collections.addAll(children,f.domain);Collections.addAll(children,f.values);}
        for(IValue c:children)max=Math.max(max,shape(c,depth+1,types));return max;
    }
    public static void main(String[] args)throws Exception{
        if(args.length!=5)throw new IllegalArgumentException("model module cfg depth output");
        int limit=Integer.parseInt(args[3]);if(limit<1||limit>12)throw new IllegalArgumentException("1..12");
        Path model=Paths.get(args[0]).toAbsolutePath(),out=Paths.get(args[4]);Files.createDirectories(out);
        FP64.Init(80);ToolIO.setUserDir(model.toString());FastTool tool=new FastTool("",args[1],args[2],new SimpleFilenameToStream(new String[]{model.toString()}),Tool.Mode.MC);
        boolean coffee=args[1].equals("CoffeeCan");
        GpuModelWorkloadProbe.Initial init=new GpuModelWorkloadProbe.Initial(coffee?32:4096);
        boolean complete=true;try{tool.getInitStates(init);}catch(GpuModelWorkloadProbe.InitLimit expected){complete=false;}
        if(!coffee&&!complete)throw new IllegalStateException("Init budget");
        TLCState prototype=init.states.get(0);
        GpuCheckedTlaSuccessorCompiler.compileActions(tool,prototype,tool.getActions(),tool.getInvariants(),tool.getImpliedActions(),null,true);
        String[] names=CheckedValueEncoder.encodeSemanticState(prototype).variableNames;
        Map<Long,TLCState> frontier=new TreeMap<>();for(TLCState s:init.states)frontier.put(s.fingerPrint(tool),s);
        java.util.Set<Long> visited=new HashSet<>(frontier.keySet());
        List<Group> groups=new ArrayList<>();List<String> metadata=new ArrayList<>(),profile=new ArrayList<>(),sources=new ArrayList<>();
        metadata.add("index\tdepth\taction\tbranches\tbytes\tmax_depth\tid\tsource\ttarget");
        profile.add("depth\tsources\tgenerated\taccepted\tbytes\tmax_depth\tvalue_types");sources.add("depth\tsource_fp\tcandidates\tby_action\tnext_cpu_ns");
        int total=0;
        for(int depth=1;depth<=limit&&!frontier.isEmpty();depth++){
            Map<Long,TLCState> next=new TreeMap<>();Map<Integer,List<Sample>> strata=new TreeMap<>();
            long count=0,bytes=0;int maxDepth=0;Map<String,Long> types=new TreeMap<>();
            for(TLCState source:frontier.values()){
                List<Sample> all=new ArrayList<>();long begin=System.nanoTime();List<Integer> actions=new ArrayList<>();
                for(int a=0;a<tool.getActions().length;a++){
                    StateVec successors=tool.getNextStates(tool.getActions()[a],source);actions.add(successors.size());
                    for(int i=0;i<successors.size();i++){
                        TLCState s=successors.elementAt(i);if(++count>1048576)throw new IllegalStateException("candidate cap");
                        Sample sample=new Sample();sample.source=source.toString().replace('\n',' ');sample.target=s.toString().replace('\n',' ');
                        sample.id=sha(a+"\t"+sample.source+"\t"+sample.target);sample.action=a;sample.state=s;
                        sample.bytes=CheckedValueEncoder.encodeSemanticState(s).heap.length*8L+names.length*4L;bytes+=sample.bytes;
                        for(String n:names)maxDepth=Math.max(maxDepth,shape(s.lookup(n),1,types));
                        all.add(sample);
                        if(visited.add(s.fingerPrint(tool)))next.put(s.fingerPrint(tool),s);
                    }
                }
                sources.add(depth+"\t"+String.format("%016x",source.fingerPrint(tool))+"\t"+all.size()+"\t"+actions+"\t"+(System.nanoTime()-begin));
                for(Sample s:all){s.branch=all.size();List<Sample> bucket=strata.computeIfAbsent(s.action,k->new ArrayList<>());bucket.add(s);bucket.sort(Comparator.comparing(x->x.id));if(bucket.size()>16)bucket.remove(bucket.size()-1);}
            }
            if(next.size()>131072||visited.size()>262144)throw new IllegalStateException("state cap");
            Group group=new Group();List<Long> heap=new ArrayList<>();
            for(List<Sample> bucket:strata.values())for(Sample s:bucket){
                CheckedValueEncoder.EncodedSemanticState encoded=CheckedValueEncoder.encodeSemanticState(s.state);int base=heap.size();
                for(long w:CheckedValueEncoder.rebasedSemanticHeap(encoded.heap,base))heap.add(w);
                long[] roots=new long[names.length];for(int i=0;i<roots.length;i++)roots[i]=base+encoded.roots[i];
                group.samples.add(s);group.roots.add(roots);
                int md=0;for(String n:names)md=Math.max(md,shape(s.state.lookup(n),1,new TreeMap<>()));
                metadata.add(total++ +"\t"+depth+"\t"+s.action+"\t"+s.branch+"\t"+s.bytes+"\t"+md+"\t"+s.id+"\t"+s.source+"\t"+s.target);
            }
            group.heap=new long[heap.size()];for(int i=0;i<heap.size();i++)group.heap[i]=heap.get(i);groups.add(group);
            profile.add(depth+"\t"+frontier.size()+"\t"+count+"\t"+next.size()+"\t"+bytes+"\t"+maxDepth+"\t"+types);
            frontier=next;
        }
        Method table=CheckedValueEncoder.class.getDeclaredMethod("semanticStringTable");table.setAccessible(true);Object strings=table.invoke(null);
        Map<String,Object> fields=new HashMap<>();for(Field f:strings.getClass().getDeclaredFields()){f.setAccessible(true);fields.put(f.getName(),f.get(strings));}
        long[] ids=(long[])fields.get("ids");int[] tokens=(int[])fields.get("tokens"),offsets=(int[])fields.get("offsets");char[] chars=(char[])fields.get("chars");
        List<int[]> maps=new ArrayList<>();int models=ModelValue.mvs==null?0:ModelValue.mvs.length;int[] identity=new int[models];for(int i=0;i<models;i++)identity[i]=i;maps.add(identity);
        if(tool.hasSymmetry())for(tlc2.value.IMVPerm p:tool.getSymmetryPerms()){
            int[] map=new int[models];for(int i=0;i<models;i++){IValue v=p.get(ModelValue.mvs[i]);map[i]=v==null?i:((ModelValue)v).index;}
            boolean seen=false;for(int[] prior:maps)if(Arrays.equals(prior,map))seen=true;if(!seen)maps.add(map);
        }
        try(DataOutputStream data=new DataOutputStream(new BufferedOutputStream(Files.newOutputStream(out.resolve("replay.bin"))))){
            data.writeInt(0x53594d31);data.writeLong(FP64.getIrredPoly());data.writeInt(ids.length);
            for(int i=0;i<ids.length;i++){data.writeLong(ids[i]);data.writeInt(tokens[i]);data.writeInt(offsets[i+1]-offsets[i]);for(int c=offsets[i];c<offsets[i+1];c++)data.writeChar(chars[c]);}
            data.writeInt(models);for(int i=0;i<models;i++){data.writeLong(CheckedValueEncoder.stableStringId(ModelValue.mvs[i].val.toString()));data.writeInt(ModelValue.mvs[i].type);}
            data.writeInt(maps.size());for(int[] map:maps)for(int v:map)data.writeInt(v);data.writeInt(groups.size());
            for(Group group:groups){data.writeInt(group.heap.length);for(long w:group.heap)data.writeLong(w);data.writeInt(group.samples.size());
                for(int i=0;i<group.samples.size();i++){Sample s=group.samples.get(i);text(data,s.id);data.writeInt(names.length);for(long r:group.roots.get(i))data.writeLong(r);data.writeLong(s.state.fingerPrint(tool));long fp=FP64.New();for(String n:names)fp=s.state.lookup(n).fingerPrint(fp);data.writeLong(fp);}
            }
        }
        Files.write(out.resolve("samples.tsv"),metadata);Files.write(out.resolve("profile.tsv"),profile);Files.write(out.resolve("sources.tsv"),sources);
        System.out.println("FIXTURE_COMPLETE samples="+total+" init_complete="+complete+" CPU_ENCODED_ONLY=true no_bfs_result=true");
    }
}
