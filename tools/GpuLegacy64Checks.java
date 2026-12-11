package tlc2.tool.gpu;

import java.nio.file.*;
import java.util.*;
import tlc2.tool.*;
import tlc2.tool.impl.*;
import tlc2.util.FP64;
import tlc2.value.impl.*;
import util.*;

/** Independent integer-arithmetic oracle and representation gate, not a TLC FP64 oracle. */
public final class GpuLegacy64Checks {
    static final long GOLD = 0x9e3779b97f4a7c15L;
    static void need(boolean ok, String reason) { if (!ok) throw new AssertionError(reason); }
    static long mix(long x) {
        x = (x ^ (x >>> 30)) * 0xbf58476d1ce4e5b9L;
        x = (x ^ (x >>> 27)) * 0x94d049bb133111ebL;
        return x ^ (x >>> 31);
    }
    static long fold(long seed, long sum, long xor, int n) {
        return mix(seed ^ mix(sum + GOLD) ^ Long.rotateLeft(xor, 17) ^ ((long)n << 48));
    }
    static long hash(long[] heap, int root) {
        long h = heap[root]; int tag = (int)(h >>> 56), n = (int)((h >>> 32) & 0xffffffL);
        long identityHeader = tag == CheckedValueEncoder.TAG_SET_ENUM ? h & ~1L : h;
        long fp = mix((GOLD ^ (long)tag * 0x100000001b3L) ^ identityHeader), sum = 0, xor = 0;
        switch (tag) {
        case 0: case 1: case 2: return fp;
        case 9: return mix(fp ^ mix(heap[root + 1]));
        case 3: case 8:
            return mix(fp ^ mix(heap[root + 1]) ^ mix(heap[root + 2] + (1L << 32)));
        case 255: return mix(fp ^ mix(heap[root + 1]));
        case 4:
            for (int i=0; i<n; i++) fp ^= mix(hash(heap, (int)heap[root+1+i]) + GOLD + ((long)i << 32));
            return mix(fp);
        case 5:
            for (int i=0; i<n; i++) {
                long v = hash(heap, (int)heap[root+1+i]); sum += v; xor ^= mix(v + 0x517cc1b727220a95L);
            }
            return fold(fp, sum, xor, n);
        case 6:
            if ((int)h == 1) {
                fp ^= mix(heap[root+1]) ^ mix(heap[root+2] + 1);
                for (int i=0; i<n; i++) fp ^= mix(hash(heap, (int)heap[root+3+i]) + ((long)i << 32));
                return mix(fp);
            }
            need((int)h == 0, "unsupported oracle function domain");
            for (int i=0; i<n; i++) {
                long v = mix(hash(heap, (int)heap[root+1+i])
                        ^ mix(hash(heap, (int)heap[root+1+n+i]) + 0x94d049bb133111ebL));
                sum += v; xor ^= v;
            }
            return fold(fp, sum, xor, n);
        case 7:
            for (int i=0; i<n; i++) {
                long v = mix(heap[root+1+i] ^ hash(heap, (int)heap[root+1+n+i])); sum += v; xor ^= v;
            }
            return fold(fp, sum, xor, n);
        default: throw new AssertionError("oracle unknown tag " + tag);
        }
    }
    static long stateHash(long[] heap, long... roots) {
        long fp = 0x6a09e667f3bcc909L ^ roots.length;
        for (int i=0; i<roots.length; i++) fp = Long.rotateLeft(fp ^ mix(hash(heap, (int)roots[i]) + GOLD + ((long)i << 32)), 23);
        return mix(fp);
    }
    static final class Heap {
        final List<Long> words = new ArrayList<>();
        int object(int tag, int n, long aux, long... payload) {
            int root=words.size();words.add(((long)tag << 56) | ((long)n << 32) | (aux & 0xffffffffL));
            for(long word:payload)words.add(word);return root;
        }
        long[] array() { return words.stream().mapToLong(Long::longValue).toArray(); }
    }
    static final class Fixtures {
        final Heap h = new Heap();
        final Map<String,Integer> roots = new LinkedHashMap<>();
        final List<String[]> equal = new ArrayList<>();
        void root(String name,int root) { roots.put(name,root); }
        void equal(String a,String b) { equal.add(new String[]{a,b}); }
        Fixtures() {
            int one=h.object(2,0,1),two=h.object(2,0,2),three=h.object(2,0,3);
            root("int-min",h.object(2,0,Integer.MIN_VALUE)); root("int-max",h.object(2,0,Integer.MAX_VALUE));
            root("false",h.object(1,0,0));root("true",h.object(1,0,1));
            root("set12",h.object(5,2,0,one,two));root("set21",h.object(5,2,0,two,one));
            root("set112",h.object(5,3,0,one,one,two));root("interval12",h.object(8,0,0,1,2));
            root("empty-set",h.object(5,0,0));root("empty-interval",h.object(8,0,0,2,1));
            root("tuple",h.object(4,2,0,two,three));root("fcn-interval",h.object(6,2,1,1,2,two,three));
            root("fcn-explicit",h.object(6,2,0,one,two,two,three));
            root("fcn-reordered",h.object(6,2,0,two,one,three,two));
            long a=CheckedValueEncoder.registerSemanticString("a"),b=CheckedValueEncoder.registerSemanticString("b");
            int sa=h.object(9,0,a,a),sb=h.object(9,0,b,b);
            root("record",h.object(7,2,0,a,b,one,two));root("record-reordered",h.object(7,2,0,b,a,two,one));
            root("record-function",h.object(6,2,0,sa,sb,one,two));
            int nested=h.object(4,3,0,roots.get("record"),roots.get("set12"),roots.get("fcn-explicit"));
            root("nested",nested);
            int deep=one;for(int i=0;i<16;i++)deep=h.object(4,1,0,deep);root("depth16",deep);
            equal("set12","set21");equal("set12","set112");equal("set12","interval12");
            equal("empty-set","empty-interval");equal("tuple","fcn-interval");
            equal("tuple","fcn-explicit");equal("fcn-explicit","fcn-reordered");
            equal("record","record-reordered");equal("record","record-function");
        }
    }
    static FastTool tool(String dir, String module, String cfg) {
        Path path=Paths.get(dir).toAbsolutePath();ToolIO.setUserDir(path.toString());FP64.Init(80);
        return new FastTool("",module,cfg,new SimpleFilenameToStream(new String[]{path.toString()}),Tool.Mode.MC);
    }
    static void config(String[] args) {
        FastTool tool=tool(args[1],args[2],args[3]);
        GpuCheckedExecutionPlan.select(tool,tool.getInitStates().size(),true,!tool.livenessIsTrue());
        System.out.println("LEGACY_CONFIG_ACCEPTED");
    }
    public static void main(String[] args) throws Exception {
        if(args[0].equals("config")){ config(args);return; }
        Fixtures fixtures=new Fixtures();
        FastTool tool=tool("gpu_generic_tests","GGpuSharedChecks","GGpuSharedCapacity");
        TLCState init=tool.getInitStates().first();
        CheckedValueEncoder.EncodedSemanticState template=CheckedValueEncoder.encodeSemanticState(init);
        GpuCheckedAutoFrontier.init(1024,1,tool,GpuCheckedExecutionPlan.select(tool,1,true,false),null,null);
        try {
            GpuCheckedAutoFrontier.appendInitial(init);GpuCheckedAutoFrontier.appendInitial(init);
            GpuCheckedAutoFrontier.finishInitial();
            need(GpuCheckedAutoFrontier.stats()[1]==1&&GpuCheckedAutoFrontier.stats()[2]==1,
                    "duplicate Init states were scheduled");
            need(GpuCheckedAutoFrontier.usesGpuSemanticBackend(),"semantic visited required");
            System.out.println("LEGACY_ACTIVE_CONFIG mode_stack_capacity_digestPages="
                    +Arrays.toString(GPUCheckedKernel.semanticValidationIdentityConfig()));
            System.out.println("LEGACY_CLASS_SOURCE "+GpuCheckedAutoFrontier.class.getProtectionDomain().getCodeSource().getLocation());
            for(String line:Files.readAllLines(Paths.get("/proc/self/maps")))
                if(line.contains("libtlc_gpu"))System.out.println("LEGACY_NATIVE_MAP "+line);
            boolean legacy=GpuCheckedIdentity.configured()==GpuCheckedIdentity.LEGACY64;
            long[] heap=fixtures.h.array(),roots=fixtures.roots.values().stream().mapToLong(Integer::longValue).toArray();
            long[] wide=GPUCheckedKernel.semanticValidationIdentity(heap,roots,1,false);
            long[] narrow=GPUCheckedKernel.semanticValidationIdentity(heap,roots,1,true);
            need(Arrays.equals(wide,narrow),"32/64 root dispatch mismatch");
            int index=0;Map<String,Long> fingerprints=new LinkedHashMap<>();
            Map<String,TLCState> decoded=new LinkedHashMap<>();
            for(Map.Entry<String,Integer> fixture:fixtures.roots.entrySet()) {
                long expected=stateHash(heap,fixture.getValue());
                if(legacy)need(wide[2*index]==expected && wide[2*index+1]==0,"old-hash oracle " + fixture.getKey());
                fingerprints.put(fixture.getKey(),wide[2*index]);
                decoded.put(fixture.getKey(),CheckedValueEncoder.decodeSemanticState(template,heap,new int[]{fixture.getValue()},0,1));
                System.out.printf("LEGACY_FIXTURE name=%s root=%d oracle=%016x actual=%016x digest=%016x%n",
                        fixture.getKey(),fixture.getValue(),expected,wide[2*index],wide[2*index+1]);index++;
            }
            // Preserve complete raw inputs and outputs as well as readable records.
            Path dir=Paths.get(args[1]);Files.createDirectories(dir);
            Files.write(dir.resolve("heap.txt"),Arrays.toString(heap).getBytes(java.nio.charset.StandardCharsets.US_ASCII));
            Files.write(dir.resolve("roots.txt"),fixtures.roots.toString().getBytes(java.nio.charset.StandardCharsets.US_ASCII));
            Files.write(dir.resolve("pairs.txt"),Arrays.toString(wide).getBytes(java.nio.charset.StandardCharsets.US_ASCII));
            long[] keys=new long[roots.length],digests=new long[roots.length];
            for(int i=0;i<roots.length;i++){keys[i]=wide[2*i];digests[i]=wide[2*i+1];}
            int[] ids=GPUCheckedKernel.semanticValidationVisitedIds(keys,digests);
            need(Arrays.equals(ids,GPUCheckedKernel.semanticValidationVisitedIds(keys,digests)),"consecutive duplicate IDs");
            Files.write(dir.resolve("ids.txt"),Arrays.toString(ids).getBytes(java.nio.charset.StandardCharsets.US_ASCII));
            List<String> normalized=new ArrayList<>();index=0;
            for(String name:fixtures.roots.keySet()) {
                normalized.add(name+"\t"+fixtures.roots.get(name)+"\t"+Long.toUnsignedString(wide[2*index])
                        +"\t"+Long.toUnsignedString(wide[2*index+1])+"\t"+ids[index]+"\t"
                        +GpuCurrentFrontierOracle.plain(decoded.get(name)));index++;
            }
            Files.write(dir.resolve("normalized.tsv"),normalized,java.nio.charset.StandardCharsets.US_ASCII);
            if(args[0].equals("representations")) {
                int failures=0;
                for(String[] pair:fixtures.equal) {
                    boolean sameValue=decoded.get(pair[0]).equals(decoded.get(pair[1]));
                    need(sameValue,"fixture is not TLC-equal " + Arrays.toString(pair));
                    int a=new ArrayList<>(fixtures.roots.keySet()).indexOf(pair[0]),b=new ArrayList<>(fixtures.roots.keySet()).indexOf(pair[1]);
                    boolean sameIdentity=ids[a]==ids[b];
                    System.out.printf("LEGACY_REPRESENTATION a=%s b=%s tlc_equal=%s identity_equal=%s id_a=%d id_b=%d%n",
                            pair[0],pair[1],sameValue,sameIdentity,ids[a],ids[b]);
                    if(!sameIdentity)failures++;
                }
                need(failures==0,"TLC-equal representations split into " + failures + " unequal identity pairs");
            } else {
                need(legacy,"old oracle test requires legacy64");
                int[] special=GPUCheckedKernel.semanticValidationVisitedIds(new long[]{0,1,0,777,777},new long[5]);
                need(special[0]>0&&special[1]>0&&special[0]!=special[1]&&special[0]==special[2],"zero remapped/merged");
                need(special[3]==special[4],"forced collision identity boundary");
                need(!decoded.get("int-min").equals(decoded.get("int-max")),"collision witnesses must differ");
                System.out.println("LEGACY_COLLISION_WITNESS key=777 left="
                        +GpuCurrentFrontierOracle.plain(decoded.get("int-min"))+" right="
                        +GpuCurrentFrontierOracle.plain(decoded.get("int-max")));
                System.out.println("LEGACY_FORCED_COLLISION distinct_semantic_values_assigned_key_777=merged ids="+Arrays.toString(special));
                // Property changes cannot alter the active device mode or its digest.
                System.setProperty(GpuCheckedIdentity.PROPERTY,"fp64-digest");
                need(Arrays.equals(wide,GPUCheckedKernel.semanticValidationIdentity(heap,roots,1,false)),"runtime mode switched");
                boolean rejected=false;try{GPUCheckedKernel.semanticIdentityConfigure(0);}catch(RuntimeException expected){rejected=true;}
                need(rejected,"native accepted mode change after Init");
                need(GpuCheckedAutoFrontier.step()==2&&GpuCheckedAutoFrontier.step()==0,"Init/Next/source visited identities diverged");
                long depth=GpuCheckedAutoFrontier.stats()[3];
                need(GpuCheckedAutoFrontier.step()==0&&GpuCheckedAutoFrontier.stats()[3]==depth,"duplicate empty commit");
            }
            System.out.println("LEGACY_CHECK_PASS case="+args[0]);
        } finally {
            GPUCheckedKernel.genericFrontierInit(0,0,0,0,0,false,0,0,0,0,0,0,0,0,0,0,-1,0,-1,0,0L,null,null,false,false,false,false);
        }
    }
}
