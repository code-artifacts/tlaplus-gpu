package tlc2.tool.gpu;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicIntegerArray;
import java.util.concurrent.atomic.AtomicReference;

/** Deterministic Java ownership tests. JNI owns a callback which throws. */
public final class GpuRepairOwnership {
    static void need(boolean ok, String why) { if (!ok) throw new AssertionError(why); }
    static void await(CountDownLatch latch) {
        try { need(latch.await(5, TimeUnit.SECONDS), "barrier timeout"); }
        catch (InterruptedException e) { Thread.currentThread().interrupt(); throw new IllegalStateException(e); }
    }
    static ByteBuffer packet(int id) {
        ByteBuffer b=ByteBuffer.allocateDirect(128).order(ByteOrder.nativeOrder());
        b.putLong(0,GpuCsrEdgePipeline.MAGIC);b.putLong(8,3);b.putLong(16,id);
        b.putLong(32,1);b.putLong(112,128);return b;
    }
    static int id(ByteBuffer b) { return (int)b.getLong(16); }
    static void join(Thread thread) throws Exception { thread.join(5000);need(!thread.isAlive(),"thread did not exit"); }
    static void throwsError(Runnable action) { boolean failed=false;try{action.run();}catch(RuntimeException e){failed=true;}need(failed,"missing error"); }
    static Thread checkedThread(Runnable action, AtomicReference<Throwable> failure) {
        return new Thread(()->{try{action.run();}catch(Throwable error){failure.set(error);}});
    }
    static void joinChecked(Thread thread, AtomicReference<Throwable> failure) throws Exception {
        join(thread);if(failure.get()!=null)throw new AssertionError("worker assertion failed",failure.get());
    }
    static void callback(GpuCsrEdgePipeline pipe, ByteBuffer b, AtomicIntegerArray releases) {
        try { pipe.acceptNativeCsr(b); }
        catch(RuntimeException e) { releases.incrementAndGet(id(b));throw e; } // native's existing exception branch
    }
    static void failure(boolean full, boolean interrupt) throws Exception {
        AtomicIntegerArray releases=new AtomicIntegerArray(4);
        CountDownLatch active=new CountDownLatch(1), finish=new CountDownLatch(1);
        GpuCsrEdgePipeline pipe=new GpuCsrEdgePipeline((b,d)->{active.countDown();await(finish);throw new IllegalStateException("business");},
            b->need(releases.incrementAndGet(id(b))==1,"double release"),1,()->{});
        callback(pipe,packet(0),releases);await(active);
        if(full)callback(pipe,packet(1),releases);
        AtomicReference<Throwable> result=new AtomicReference<>();
        Thread producer=new Thread(()->{try{callback(pipe,packet(2),releases);}catch(Throwable e){result.set(e);}});
        if(full) {
            producer.start();
            while(producer.getState()!=Thread.State.WAITING && producer.isAlive()) Thread.yield();
            if(interrupt)producer.interrupt();
        }
        finish.countDown();
        if(full){join(producer);need(result.get()!=null,"producer accepted after failure");}
        throwsError(pipe::awaitDrained);throwsError(pipe::close);
        throwsError(()->callback(pipe,packet(3),releases));
        need(releases.get(0)==1&&releases.get(3)==1,"missing release");
        if(full)need(releases.get(1)==1&&releases.get(2)==1,"queued/rejected release");
        need(!((Thread)GpuCurrentFrontierOracle.field(pipe,"consumer")).isAlive(),"consumer live");
    }
    static void beforeAdmission(boolean close) throws Exception {
        AtomicIntegerArray releases=new AtomicIntegerArray(2);
        CountDownLatch ready=new CountDownLatch(1), proceed=new CountDownLatch(1);
        GpuCsrEdgePipeline pipe=new GpuCsrEdgePipeline((b,d)->{},b->releases.incrementAndGet(id(b)),1,()->{ready.countDown();await(proceed);});
        AtomicReference<Throwable> failure=new AtomicReference<>();
        Thread producer=checkedThread(()->throwsError(()->callback(pipe,packet(0),releases)),failure);
        producer.start();await(ready);
        if(close)pipe.close();else producer.interrupt();
        proceed.countDown();joinChecked(producer,failure);pipe.close();
        need(releases.get(0)==1,"pretransfer ownership");
    }
    static void failureBeforeOffer() throws Exception {
        AtomicIntegerArray releases=new AtomicIntegerArray(2);
        CountDownLatch working=new CountDownLatch(1), admitted=new CountDownLatch(1),fail=new CountDownLatch(1),offer=new CountDownLatch(1);
        java.util.concurrent.atomic.AtomicInteger n=new java.util.concurrent.atomic.AtomicInteger();
        GpuCsrEdgePipeline pipe=new GpuCsrEdgePipeline((b,d)->{working.countDown();await(fail);throw new IllegalStateException("business");},
            b->releases.incrementAndGet(id(b)),1,()->{if(n.incrementAndGet()==2){admitted.countDown();await(offer);}});
        callback(pipe,packet(0),releases);await(working);
        AtomicReference<Throwable> failure=new AtomicReference<>();
        Thread producer=checkedThread(()->throwsError(()->callback(pipe,packet(1),releases)),failure);
        producer.start();await(admitted);fail.countDown();throwsError(pipe::awaitDrained);
        offer.countDown();joinChecked(producer,failure);throwsError(pipe::close);
        need(releases.get(0)==1&&releases.get(1)==1,"failure/admission release");
    }
    public static void main(String[] args) throws Exception {
        failure(false,false);failure(true,false);failure(true,true);
        beforeAdmission(true);beforeAdmission(false);failureBeforeOffer();
        System.out.println("REPAIR_OWNERSHIP_PASS cases=6 no_sleep=true");
    }
}
