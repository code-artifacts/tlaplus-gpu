package tlc2.tool.gpu;

import java.util.*;

/** Uses the production allocator and CAS table, not a simulated visited map. */
public final class GpuVisitedLayoutChecks {
    static void need(boolean value, String message) { if (!value) throw new AssertionError(message); }
    static void rejected(Runnable op, String message) {
        boolean failed = false;
        try { op.run(); } catch (IllegalArgumentException expected) { failed = true; }
        need(failed, message);
    }
    static void cleanup() {
        GPUCheckedKernel.genericFrontierInit(0,0,0,0,0,false,0,0,0,0,0,0,0,0,0,0,-1,0,-1,0,0L,null,null,false,false,false,false);
        long[] q = GPUCheckedKernel.semanticVisitedLayout(1);
        need(q[1] == 0 && q[6] == 0 && q[7] == 0 && q[8] == 0 && q[14] == 0 && q[15] == 0, "cleanup left visited allocations");
        System.out.println("VISITED_CLEANUP " + Arrays.toString(q));
    }
    static void metadata() {
        GPUCheckedKernel.semanticBackendPrepare(true,0,1,new int[0],new long[0],new int[0],
                new long[]{1},new int[]{1},new int[]{0,1},new char[]{'a'},1L,12,-1,new int[0],
                -1,-1,-1,0,0L,0L,0L,0L,0L);
    }
    static void allocate() {
        GPUCheckedKernel.genericFrontierInit(1024,1,1048576,8192,98304,false,70,4,1024,0,
                0,0,0,0,0,0,-1,0,-1,0,0L,null,null,false,false,false,false);
    }
    static void init(int mode) {
        metadata();
        rejected(() -> GPUCheckedKernel.semanticIdentityPrepare(2,mode,mode==2?2:1), "version accepted");
        rejected(() -> GPUCheckedKernel.semanticIdentityPrepare(1,99,1), "unknown mode accepted");
        rejected(() -> GPUCheckedKernel.semanticIdentityPrepare(1,mode,mode==2?1:2), "wrong layout accepted");
        GPUCheckedKernel.semanticIdentityPrepare(1,mode,mode==2?2:1);
        rejected(() -> GPUCheckedKernel.semanticIdentityPrepare(1,mode,mode==2?2:1), "repeat prepare accepted");
        allocate();
        rejected(() -> GPUCheckedKernel.semanticIdentityPrepare(1,mode,mode==2?2:1), "active prepare accepted");
        rejected(() -> metadata(), "active metadata replacement accepted");
        rejected(() -> GPUCheckedKernel.semanticVisitedLayout(0), "unversioned query accepted");
        long[] q = GPUCheckedKernel.semanticVisitedLayout(1);
        int digests = mode==2?0:2;
        long expected = 8192L*(mode==2?12:20)+2L*(mode==2?16:24)+4;
        need(q.length==20 && q[0]==1 && q[1]==1 && q[2]==mode && q[4]==8192
                && q[6]==2 && q[7]==digests && q[8]==2 && q[10]==(mode==2?0:65536)
                && q[13]==expected && q[14]==expected && q[15]==(mode==2?0:1)
                && q[19]==98304,"actual layout " + Arrays.toString(q));
        System.out.println("VISITED_ACTIVE " + Arrays.toString(q));
    }
    static long mix(long x) {
        x=(x^(x>>>30))*0xbf58476d1ce4e5b9L; x=(x^(x>>>27))*0x94d049bb133111ebL; return x^(x>>>31);
    }
    static void concurrent(int mode) {
        int count=32768;
        long[] keys = new long[count], digests = new long[count];
        for(int i=0;i<count;i++)keys[i]=i%4096;
        int[] ids=GPUCheckedKernel.semanticValidationVisitedIds(keys,digests);
        Map<Long,Integer> known=new HashMap<>();Set<Integer> unique=new HashSet<>();
        for(int i=0;i<count;i++) {
            need(ids[i]>0,"unpublished ID");
            Integer old=known.putIfAbsent(keys[i],ids[i]); need(old==null||old==ids[i],"duplicate key ID");
            unique.add(ids[i]);
        }
        need(unique.size()==4096,"ID alias/lost key");
        need(Arrays.equals(ids,GPUCheckedKernel.semanticValidationVisitedIds(keys,digests)),"unstable IDs");
        // Force a cluster across the 4095/4096 page boundary.
        long[] cluster=new long[128];int n=0;
        for(long key=100000;n<cluster.length;key++)if((mix(key)&8191)==4095)cluster[n++]=key;
        int[] c=GPUCheckedKernel.semanticValidationVisitedIds(cluster,new long[cluster.length]);
        for(int id:c)need(id>0&&unique.add(id),"cluster alias");
        need(Arrays.equals(c,GPUCheckedKernel.semanticValidationVisitedIds(cluster,new long[cluster.length])),"cross-page lookup");
        if(mode==2) {
            rejected(() -> GPUCheckedKernel.semanticValidationVisitedIds(new long[]{0},new long[]{1}),"nonzero digest silently accepted");
        } else {
            int[] pair=GPUCheckedKernel.semanticValidationVisitedIds(new long[]{0,0},new long[]{222,333});
            need(pair[0]!=pair[1]&&!unique.contains(pair[0])&&!unique.contains(pair[1]),"digest separation");
        }
        System.out.println("VISITED_CONCURRENT_PASS mode="+mode+" threads="+count+" unique=4096 cluster=128 pages=2");
    }
    static void full() {
        long[] keys=new long[8192];for(int i=0;i<keys.length;i++)keys[i]=i;
        int[] ids=GPUCheckedKernel.semanticValidationVisitedIds(keys,new long[keys.length]);
        Set<Integer> unique=new HashSet<>();for(int id:ids)need(id>0&&unique.add(id),"full table alias/loss");
        for(int repeat=0;repeat<3;repeat++) {
            boolean failed=false;
            try {GPUCheckedKernel.semanticValidationVisitedIds(new long[]{0,100000,1,100001},new long[4]);}
            catch(IllegalStateException expected){failed=true;}
            need(failed,"full table did not fail");
            need(Arrays.equals(ids,GPUCheckedKernel.semanticValidationVisitedIds(keys,new long[keys.length])),"failure corrupted published IDs");
        }
        System.out.println("VISITED_FULL_PASS slots=8192 repeated_failures=3");
    }
    public static void main(String[] args) {
        if(args.length!=1)throw new IllegalArgumentException("cycles|full|partial");
        if(args[0].equals("abi")) {
            System.out.println("VISITED_ABI " + GPUCheckedKernel.semanticVisitedLayoutVersion());
            return;
        }
        try {
            if(args[0].equals("partial")) {
                metadata();GPUCheckedKernel.semanticIdentityPrepare(1,2,2);
                boolean failed=false;try {allocate();}catch(RuntimeException expected) {failed=true;System.out.println("VISITED_EXPECTED "+expected);}
                need(failed,"allocation failure not injected");cleanup();cleanup();
            } else {
                if(args[0].equals("cycles")) {
                    for(int mode:new int[]{2,0,1,2}) {init(mode);concurrent(mode);cleanup();cleanup();}
                    metadata();rejected(() -> allocate(),"missing pre-allocation identity accepted");cleanup();
                } else {init(2);full();}
            }
            System.out.println("VISITED_LAYOUT_PASS " + args[0]);
        } finally {cleanup();}
    }
}
