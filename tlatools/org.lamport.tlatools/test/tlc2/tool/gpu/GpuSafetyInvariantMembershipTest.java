package tlc2.tool.gpu;

import static org.junit.Assert.*;
import java.util.Arrays;
import org.junit.Test;
import tlc2.value.impl.*;
import util.UniqueString;

/** Host compilation of the recursive GPU checker against TLC, without a CUDA context. */
public class GpuSafetyInvariantMembershipTest {
    private static UniqueString[] names(final String... names) {
        return Arrays.stream(names).map(UniqueString::uniqueStringOf).toArray(UniqueString[]::new);
    }
    private static void verify(final Value element, final Value type, final boolean expected) {
        assertEquals(expected, type.member(element));
        final GenericCheckedValueEncoder.EncodedSemanticValue e = GenericCheckedValueEncoder.encodeSemanticValue(element);
        final GenericCheckedValueEncoder.EncodedSemanticValue s = GenericCheckedValueEncoder.encodeSemanticValue(type);
        final long[] heap = Arrays.copyOf(e.heap, e.heap.length + s.heap.length);
        GenericCheckedValueEncoder.copySemanticHeap(s.heap, heap, e.heap.length);
        final long[] result = GPUFiniteSafetyKernel.validateInvariantMembership(heap, e.root, e.heap.length + s.root);
        assertArrayEquals(new long[] {expected ? 1 : 0, expected ? 1 : 0}, result);
    }

    @Test public void nestedRecordsAndFunctionsDetectBadRangesAndFields() {
        final Value innerType = new SetOfRcdsValue(names("bal", "cmd"),
                new Value[] {new IntervalValue(0, 2), new IntervalValue(0, 3)}, false);
        final Value type = new SetOfFcnsValue(new IntervalValue(1, 3), innerType);
        final Value good = new RecordValue(names("cmd", "bal"), new Value[] {IntValue.gen(2), IntValue.gen(1)}, false);
        final Value bad = new RecordValue(names("bal", "cmd"), new Value[] {IntValue.gen(1), IntValue.gen(99)}, false);
        final Value missing = new RecordValue(names("cmd"), new Value[] {IntValue.gen(1)}, false);
        final Value extra = new RecordValue(names("bal", "cmd", "extra"),
                new Value[] {IntValue.gen(1), IntValue.gen(2), IntValue.gen(0)}, false);
        verify(new TupleValue(new Value[] {good, good, good}), type, true);
        for (Value invalid : new Value[] {bad, missing, extra})
            verify(new TupleValue(new Value[] {good, invalid, good}), type, false);
        verify(new TupleValue(new Value[] {good, good}), type, false);
        verify(new FcnRcdValue(new Value[] {IntValue.gen(3), IntValue.gen(1), IntValue.gen(2)},
                new Value[] {good, good, good}, false), type, true);
        verify(new FcnRcdValue(new Value[] {IntValue.gen(1), IntValue.gen(2), IntValue.gen(4)},
                new Value[] {good, good, good}, false), type, false);
    }

    @Test public void recordFunctionRepresentationsAndEmptyDomains() {
        final Value type = new SetOfRcdsValue(names("x"), new Value[] {new IntervalValue(0, 2)}, false);
        verify(new FcnRcdValue(new Value[] {new StringValue("x")}, new Value[] {IntValue.gen(1)}, true), type, true);
        verify(new FcnRcdValue(new Value[] {new StringValue("y")}, new Value[] {IntValue.gen(1)}, true), type, false);
        verify(new TupleValue(new Value[0]), new SetOfFcnsValue(new SetEnumValue(), new SetEnumValue()), true);
        final Value functionType = new SetOfFcnsValue(new SetEnumValue(new Value[] {new StringValue("x")}, true),
                new IntervalValue(0, 2));
        verify(new RecordValue(names("x"), new Value[] {IntValue.gen(1)}, false), functionType, true);
        verify(new RecordValue(names("x"), new Value[] {IntValue.gen(3)}, false), functionType, false);
    }

    @Test public void nestedSetEqualityPreservesReorderingAndNegativeResults() {
        final Value a = new RecordValue(names("n"), new Value[] {IntValue.gen(1)}, false);
        final Value b = new RecordValue(names("n"), new Value[] {IntValue.gen(2)}, false);
        final Value expected = new SetEnumValue(new Value[] {a, b}, false);
        final Value allowed = new SetEnumValue(new Value[] {expected}, false);
        final Value type = new SetOfRcdsValue(names("payload"), new Value[] {allowed}, false);
        verify(new RecordValue(names("payload"), new Value[] {new SetEnumValue(new Value[] {b, a}, false)}, false), type, true);
        verify(new RecordValue(names("payload"), new Value[] {new SetEnumValue(new Value[] {a}, false)}, false), type, false);
    }
}
