package tlc2.tool.gpu;

import static org.junit.Assert.*;
import org.junit.Test;
import tlc2.value.impl.*;
import util.UniqueString;

public class GpuCurrentFrontierOracleTest {
    @Test public void equivalentFunctionEncodingsAndNestedSets() {
        Value[] values={IntValue.gen(7),IntValue.gen(9)};
        Value tuple=new TupleValue(values);
        Value interval=new FcnRcdValue(new IntervalValue(1,2),values);
        Value explicit=new FcnRcdValue(new Value[]{IntValue.gen(2),IntValue.gen(1)},new Value[]{values[1],values[0]},false);
        assertTrue(tuple.equals(interval));assertTrue(interval.equals(explicit));
        assertEquals(GpuCurrentFrontierOracle.value(tuple),GpuCurrentFrontierOracle.value(interval));
        assertEquals(GpuCurrentFrontierOracle.value(tuple),GpuCurrentFrontierOracle.value(explicit));
        Value a=new SetEnumValue(new Value[]{tuple,interval},false);
        Value b=new SetEnumValue(new Value[]{explicit},false);
        assertTrue(a.equals(b));assertEquals(GpuCurrentFrontierOracle.value(a),GpuCurrentFrontierOracle.value(b));
    }
    @Test public void recordStringFunctionAndIntervals() {
        Value record=new RecordValue(new UniqueString[]{UniqueString.uniqueStringOf("a")},new Value[]{IntValue.gen(4)},true);
        Value function=new FcnRcdValue(new Value[]{new StringValue("a")},new Value[]{IntValue.gen(4)},true);
        assertTrue(record.equals(function));assertEquals(GpuCurrentFrontierOracle.value(record),GpuCurrentFrontierOracle.value(function));
        Value set=new SetEnumValue(new Value[]{IntValue.gen(2),IntValue.gen(1)},false);
        assertTrue(set.equals(new IntervalValue(1,2)));
        assertEquals(GpuCurrentFrontierOracle.value(set),GpuCurrentFrontierOracle.value(new IntervalValue(1,2)));
    }
    @Test public void unequalValuesAndUnambiguousFraming() {
        assertNotEquals(GpuCurrentFrontierOracle.value(new TupleValue(new Value[]{IntValue.gen(1)})),
                GpuCurrentFrontierOracle.value(new TupleValue(new Value[]{IntValue.gen(2)})));
        assertNotEquals(GpuCurrentFrontierOracle.value(IntValue.gen(1)),GpuCurrentFrontierOracle.value(new StringValue("1")));
        assertNotEquals(GpuCurrentFrontierOracle.value(new SetEnumValue(new Value[]{IntValue.gen(1)},false)),GpuCurrentFrontierOracle.value(new TupleValue(new Value[]{IntValue.gen(1)})));
    }
}
