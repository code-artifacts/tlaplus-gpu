package tlc2.tool.gpu;
import java.util.*;
public class GpuSourcePartitionChecks {
 static void require(boolean b){if(!b)throw new AssertionError();}
 static void bad(int[]d,int v,int l){try{GpuTlaCheckedFrontier.splitSourceDescriptors(d,v,l);throw new AssertionError("accepted invalid");}catch(IllegalArgumentException e){}}
 public static void main(String[]args){
  Random rng=new Random(17); long states=0;
  for(int trial=0;trial<10000;trial++){
   int vars=1+rng.nextInt(128),limit=1+rng.nextInt(40000),n=1+rng.nextInt(20);int[]input=new int[4*n];
   int root=0;
   for(int d=0;d<input.length;d+=4){input[d]=rng.nextInt(100000);input[d+1]=rng.nextInt(2000000);input[d+2]=root;input[d+3]=(1+rng.nextInt(65000))*vars;root+=input[d+3];}
   int[]saved=input.clone(),out=GpuTlaCheckedFrontier.splitSourceDescriptors(input,vars,limit);require(Arrays.equals(input,saved));
   int p=0;
   for(int d=0;d<input.length;d+=4){int first=input[d+2],end=first+input[d+3];while(first<end){require(out[p]==input[d]&&out[p+1]==input[d+1]&&out[p+2]==first);int len=out[p+3];require(len>0&&len%vars==0&&len/vars<=limit);first+=len;require(first<=end);states+=len/vars;p+=4;}}
   require(p==out.length);
  }
  int[]exact={0,100,0,16384*4};require(GpuTlaCheckedFrontier.splitSourceDescriptors(exact,4,16384)==exact);
  bad(new int[]{0,1,Integer.MAX_VALUE,2},1,1);bad(new int[]{0,1,0,3},2,1);bad(new int[]{0,1,0,Integer.MAX_VALUE},1,1);bad(new int[]{0,1,0,0},1,1);bad(new int[]{0,1,0,1},1,0);bad(new int[]{0,1,0,1},0,1);bad(new int[]{-1,1,0,1},1,1);
  System.out.println("SOURCE_PARTITION_CHECKS_COMPLETE trials=10000 roots_covered="+states+" no_gaps_or_overlaps=true overflow_rejected=true");
 }
}
