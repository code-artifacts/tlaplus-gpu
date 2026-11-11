package tlc2.tool.gpu;

import java.nio.*;
import java.nio.channels.FileChannel;
import java.nio.file.*;
import tlc2.tool.*;
import tlc2.tool.impl.FastTool;
import tlc2.tool.impl.Tool;
import tlc2.util.FP64;
import util.SimpleFilenameToStream;
import util.ToolIO;

/** Independent numerical TLC fingerprint check of preserved native targets.
 * The full oracle separately checks the recorded canonical permutation.
 */
public final class GpuRepairTraceFp64 {
    public static void main(String[] args) throws Exception {
        Path directory=Paths.get(args[0]);int layers=Integer.parseInt(args[1]);
        GpuSharedRuntimeChecks.need(layers>0&&layers<=12,"depth budget");
        Path model=Paths.get("experiment/simple/MultiPaxos-SMR").toAbsolutePath();
        ToolIO.setUserDir(model.toString());FP64.Init(80);
        FastTool tool=new FastTool("","MultiPaxos_MC","MultiPaxos_MC",
            new SimpleFilenameToStream(new String[]{model.toString()}),Tool.Mode.MC);
        TLCState prototype=tool.getInitStates().first();
        CheckedValueEncoder.EncodedSemanticState template=CheckedValueEncoder.encodeSemanticState(prototype);
        GpuCheckedTlaSuccessorIR ir=GpuCheckedTlaSuccessorCompiler.compileActions(tool,prototype,
            tool.getActions(),tool.getInvariants(),tool.getImpliedActions(),null,true);
        GpuCheckedSemanticDescriptor descriptor=GpuCheckedSemanticDescriptor.select(tool,
            GpuCheckedExecutionPlan.select(tool,1,true,false),ir,template,null);
        long total=0;
        for(int sequence=0;sequence<layers;sequence++) {
            Path path=directory.resolve(String.format("segment-%06d.bin",sequence));
            try(FileChannel file=FileChannel.open(path)) {
                GpuSharedRuntimeChecks.need(file.size()>=64&&file.size()<=536870912L,"snapshot budget");
                ByteBuffer bytes=file.map(FileChannel.MapMode.READ_ONLY,0,file.size()).order(ByteOrder.nativeOrder());
                GpuSharedRuntimeChecks.need(bytes.getLong()==0x5348504149523031L,"magic");
                int vars=Math.toIntExact(bytes.getLong()),words=Math.toIntExact(bytes.getLong());
                int width=Math.toIntExact(bytes.getLong()),count=Math.toIntExact(bytes.getLong());
                bytes.getLong();bytes.getLong();
                GpuSharedRuntimeChecks.need(bytes.getLong()==sequence&&vars==template.roots.length
                    &&width==8+2*vars&&count>=0&&count<=131072
                    &&file.size()==64L+8L*words+8L*width*count,"shape");
                long[] heap=new long[words];for(int i=0;i<words;i++)heap[i]=bytes.getLong();
                for(int i=0;i<count;i++) {
                    long[] row=new long[width];for(int j=0;j<width;j++)row[j]=bytes.getLong();
                    int[] roots=new int[vars];for(int j=0;j<vars;j++)roots[j]=Math.toIntExact(row[8+vars+j]);
                    TLCState target=CheckedValueEncoder.decodeSemanticState(template,heap,roots,0,sequence+2);
                    int permutation=Math.toIntExact(row[2]);
                    GpuSharedRuntimeChecks.need(permutation>=0&&permutation<descriptor.permutationCount(),"permutation");
                    TLCState canonical=GpuSharedCandidateOracle.permute(target,permutation,
                        descriptor.permutationMap(),descriptor.modelCount());
                    long expected=FP64.New();
                    for(tla2sany.semantic.OpDeclNode var:canonical.getVars())
                        expected=canonical.lookup(var.getName()).fingerPrint(expected);
                    GpuSharedRuntimeChecks.need(expected==row[3],"numerical FP64 mismatch layer="+(sequence+1)+" record="+i);
                }
                total+=count;System.out.println("REPAIR_TRACE_FP64_PASS depth="+(sequence+1)+" candidates="+count);
            }
        }
        System.out.println("REPAIR_TRACE_FP64_COMPLETE candidates="+total+" source=native_trace oracle=TLC_values");
    }
}
