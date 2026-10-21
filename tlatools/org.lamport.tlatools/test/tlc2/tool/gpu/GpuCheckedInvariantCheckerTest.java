package tlc2.tool.gpu;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertSame;
import static org.junit.Assert.assertTrue;
import static org.junit.Assert.fail;

import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Proxy;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayDeque;
import java.util.Deque;
import java.util.HashSet;
import java.util.Set;

import org.junit.After;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;

import tla2sany.semantic.SymbolNode;
import tlc2.tool.Action;
import tlc2.tool.ITool;
import tlc2.tool.StateVec;
import tlc2.tool.TLCState;
import tlc2.tool.impl.FastTool;
import tlc2.tool.impl.Tool;
import tlc2.util.FP64;
import tlc2.value.impl.IntValue;
import tlc2.value.impl.MethodValue;
import tlc2.value.impl.SetEnumValue;
import tlc2.value.impl.TupleValue;
import tlc2.value.impl.Value;
import util.SimpleFilenameToStream;
import util.ToolIO;

public class GpuCheckedInvariantCheckerTest {
    @Rule public final TemporaryFolder temporary = new TemporaryFolder();
    private final String userDir = ToolIO.getUserDir();

    @After public void restoreUserDir() { ToolIO.setUserDir(userDir); }

    @Test public void reusesAProjectionButChecksChangedDependencies() throws Exception {
        final FastTool tool = fixture("Projected");
        final GpuCheckedInvariantChecker checks = new GpuCheckedInvariantChecker(tool, new int[0], 4);
        assertArrayEquals(new String[] { "x" }, checks.dependencyNames(0));
        final TLCState first = tool.getInitStates().first();
        checks.check(first);
        checks.check(state(first, 0, 20));
        checks.check(state(first, 1, 20));
        assertEquals(1L, checks.hits(0));
        assertEquals(2L, checks.misses(0));
        assertEquals(2, checks.size(0));
    }

    @Test public void encodedCacheHitsAvoidFullDecodingAndMissesStillReportFullStates() throws Exception {
        final FastTool tool = fixture("Projected");
        final GpuCheckedInvariantChecker checks = GpuCheckedInvariantChecker.hostOnly(tool, new int[] { 0 });
        final TLCState first = tool.getInitStates().first();
        final CheckedValueEncoder.EncodedSemanticState encoded = CheckedValueEncoder.encodeSemanticState(first);
        checks.checkEncoded(encoded, encoded.heap, encoded.roots, 0, 2);
        final TLCState changed = state(first, 0, 20);
        final CheckedValueEncoder.EncodedSemanticState hit = CheckedValueEncoder.encodeSemanticState(changed);
        checks.checkEncoded(hit, hit.heap, hit.roots, 0, 2);
        assertEquals(1L, checks.fullStateDecodes());
        assertEquals(1L, checks.hits(0));
        final TLCState bad = state(first, 10, 30);
        final CheckedValueEncoder.EncodedSemanticState failure = CheckedValueEncoder.encodeSemanticState(bad);
        try {
            checks.checkEncoded(failure, failure.heap, failure.roots, 0, 2);
            fail("false invariant was skipped");
        } catch (GpuTlaCheckedFrontier.InvariantViolationException expected) {
            assertEquals(0, expected.invariantOrdinal());
            assertEquals(bad.lookup(first.getVars()[1].getName()),
                    expected.state().lookup(first.getVars()[1].getName()));
            assertEquals(2, expected.state().getLevel());
        }
        assertEquals(2L, checks.fullStateDecodes());
        assertEquals(1, checks.size(0));
    }

    @Test public void reportsTheCurrentViolatingStateAndNeverCachesFalse() throws Exception {
        final FastTool tool = fixture("Projected");
        final GpuCheckedInvariantChecker checks = new GpuCheckedInvariantChecker(tool, new int[0], 4);
        final TLCState first = tool.getInitStates().first();
        checks.check(first);
        final TLCState bad = state(first, 10, 20);
        for (int i = 0; i < 2; i++) {
            try {
                checks.check(bad);
                fail("false invariant was skipped");
            } catch (GpuTlaCheckedFrontier.InvariantViolationException failure) {
                assertSame(bad, failure.state());
                assertEquals(0, failure.invariantOrdinal());
            }
        }
        assertEquals(1, checks.size(0));
        assertEquals(3L, checks.misses(0));
    }

    @Test public void doesNotCacheEvaluationErrors() throws Exception {
        final FastTool tool = fixture("Partial");
        final GpuCheckedInvariantChecker checks = new GpuCheckedInvariantChecker(tool, new int[0], 4);
        assertArrayEquals(new String[] { "x" }, checks.dependencyNames(0));
        final TLCState zero = tool.getInitStates().first();
        for (int i = 0; i < 2; i++) {
            try {
                checks.check(zero);
                fail("division by zero was skipped");
            } catch (RuntimeException expected) {
                assertFalse(expected instanceof GpuTlaCheckedFrontier.InvariantViolationException);
            }
        }
        assertEquals(0, checks.size(0));
        assertEquals(2L, checks.misses(0));
    }

    @Test public void boundsTheCacheAndReevaluatesEvictedEntries() throws Exception {
        final FastTool tool = fixture("Projected");
        final GpuCheckedInvariantChecker checks = new GpuCheckedInvariantChecker(tool, new int[0], 2);
        final TLCState first = tool.getInitStates().first();
        for (int x = 0; x < 3; x++) checks.check(state(first, x, 0));
        checks.check(state(first, 0, 0));
        assertEquals(0L, checks.hits(0));
        assertEquals(4L, checks.misses(0));
        assertEquals(2, checks.size(0));
    }

    @Test public void canDisableCachingAndStillChecksCompiledInvariants() throws Exception {
        final FastTool tool = fixture("Projected");
        final GpuCheckedInvariantChecker disabled = new GpuCheckedInvariantChecker(tool, new int[0], 0);
        final GpuCheckedInvariantChecker compiled = new GpuCheckedInvariantChecker(tool, new int[] { 0 }, 4);
        assertEquals(0, disabled.dependencyNames(0).length);
        assertEquals(0, compiled.dependencyNames(0).length);
        final TLCState bad = state(tool.getInitStates().first(), 10, 0);
        for (GpuCheckedInvariantChecker checks : new GpuCheckedInvariantChecker[] { disabled, compiled }) {
            try {
                checks.check(bad);
                fail("compiled IR does not yet execute native state invariants");
            } catch (GpuTlaCheckedFrontier.InvariantViolationException expected) {
                assertSame(bad, expected.state());
            }
        }
    }

    @Test public void rejectsSideEffectsRuntimeMetadataAndHigherOrderSideEffects() throws Exception {
        final FastTool tool = fixture("LevelDependent Printing Randomized HigherOrderPrinting");
        final GpuCheckedInvariantChecker checks = new GpuCheckedInvariantChecker(tool, new int[0], 4);
        for (int invariant = 0; invariant < tool.getInvariants().length; invariant++) {
            assertEquals("unsafe invariant " + tool.getInvariants()[invariant].getName(),
                    0, checks.dependencyNames(invariant).length);
        }
    }

    @Test public void verifiesActualJavaMethodIdentityInsteadOfOperatorName() throws Exception {
        final FastTool tool = fixture("Arithmetic");
        final Value override = MethodValue.get(GpuCheckedInvariantCheckerTest.class.getMethod(
                "impurePlus", IntValue.class, IntValue.class));
        final ITool changed = (ITool) Proxy.newProxyInstance(ITool.class.getClassLoader(),
                new Class<?>[] { ITool.class }, (proxy, method, args) -> {
                    if (method.getName().equals("lookup") && args[0] instanceof SymbolNode
                            && ((SymbolNode) args[0]).getName().toString().equals("+")) return override;
                    try { return method.invoke(tool, args); }
                    catch (InvocationTargetException error) { throw error.getCause(); }
                });
        final GpuCheckedInvariantChecker checks = new GpuCheckedInvariantChecker(changed, new int[0], 4);
        assertEquals(0, checks.dependencyNames(0).length);
    }

    public static IntValue impurePlus(final IntValue x, final IntValue y) {
        return IntValue.gen((int) System.nanoTime());
    }

    @Test public void snapshotsNestedMutableRepresentations() throws Exception {
        final FastTool tool = fixture("Structured");
        final GpuCheckedInvariantChecker checks = new GpuCheckedInvariantChecker(tool, new int[0], 4);
        final TLCState first = tool.getInitStates().first();
        final SetEnumValue nested = new SetEnumValue(new Value[] { IntValue.gen(1) }, false);
        first.bind(tool.getInitStates().first().getVars()[0].getName(), new TupleValue(new Value[] { nested }));
        checks.check(first);
        nested.elems.setElementAt(IntValue.gen(2), 0);
        checks.check(first);
        final TLCState original = first.copy();
        original.bind(first.getVars()[0].getName(), new TupleValue(new Value[] {
                new SetEnumValue(new Value[] { IntValue.gen(1) }, false) }));
        checks.check(original);
        assertEquals(1L, checks.hits(0));
        assertEquals(2L, checks.misses(0));
    }

    @Test public void distinguishesHashCollisionsWithFullValueEquality() throws Exception {
        final FastTool tool = fixture("Structured");
        final GpuCheckedInvariantChecker checks = new GpuCheckedInvariantChecker(tool, new int[0], 4);
        // Folding the two FP64 halves into an int must have collisions. Find one
        // deterministically and verify that neither projection is skipped.
        final java.util.Map<Integer, TupleValue> buckets = new java.util.HashMap<Integer, TupleValue>();
        final java.util.Random random = new java.util.Random(80L);
        TupleValue a = null;
        TupleValue b = null;
        for (int i = 0; i < 300000; i++) {
            final TupleValue value = new TupleValue(new Value[] {
                    IntValue.gen(random.nextInt()), IntValue.gen(random.nextInt()) });
            final TupleValue previous = buckets.putIfAbsent(value.hashCode(), value);
            if (previous != null && !previous.equals(value)) { a = previous; b = value; break; }
        }
        assertTrue("fixture must produce a fingerprint hash collision", a != null);
        final TLCState state = tool.getInitStates().first();
        state.bind(state.getVars()[0].getName(), a);
        checks.check(state);
        state.bind(state.getVars()[0].getName(), b);
        checks.check(state);
        assertEquals(0L, checks.hits(0));
        assertEquals(2L, checks.misses(0));
        assertEquals(2, checks.size(0));
    }

    @Test public void checksDeepValuesWithoutRecursivelyBuildingCacheKeys() throws Exception {
        final FastTool tool = fixture("Structured");
        final GpuCheckedInvariantChecker checks = new GpuCheckedInvariantChecker(tool, new int[0], 4);
        Value nested = IntValue.gen(0);
        for (int i = 0; i < 96; i++) nested = new TupleValue(new Value[] { nested });
        final TLCState state = tool.getInitStates().first();
        state.bind(state.getVars()[0].getName(), nested);
        checks.check(state);
        checks.check(state);
        assertEquals(0L, checks.hits(0));
        assertEquals(2L, checks.misses(0));
        assertEquals(0, checks.size(0));
    }

    @Test public void agreesWithDirectChecksOnEveryReachableSmallKVsnapState() throws Exception {
        final FastTool tool = load("experiment/simple/KVStore", "MCKVsnap", "SmallKVsnap",
                "CONSTANTS Key = {k1} TxId = {t1, t2} NoVal = NoVal\n"
                + "INIT Init\nNEXT Next\nINVARIANTS TypeOK SnapshotIsolation\n");
        final GpuCheckedInvariantChecker checks = new GpuCheckedInvariantChecker(tool, new int[] { 0 }, 8192);
        final GpuCheckedInvariantChecker encodedChecks = GpuCheckedInvariantChecker.hostOnly(tool, new int[] { 1 });
        final Deque<TLCState> queue = new ArrayDeque<TLCState>();
        final Set<Long> visited = new HashSet<Long>();
        final TLCState initial = tool.getInitStates().first();
        visited.add(initial.fingerPrint(tool));
        queue.add(initial);
        while (!queue.isEmpty()) {
            final TLCState source = queue.removeFirst();
            for (int i = 0; i < tool.getInvariants().length; i++) {
                assertTrue(tool.getInvariants()[i].getName().toString(),
                        tool.isValid(tool.getInvariants()[i], source));
            }
            checks.check(source);
            final CheckedValueEncoder.EncodedSemanticState encoded = CheckedValueEncoder.encodeSemanticState(source);
            encodedChecks.checkEncoded(encoded, encoded.heap, encoded.roots, 0, source.getLevel());
            for (Action action : tool.getActions()) {
                final StateVec successors = tool.getNextStates(action, source);
                for (int i = 0; i < successors.size(); i++) {
                    final TLCState target = successors.elementAt(i);
                    if (visited.add(target.fingerPrint(tool))) queue.addLast(target);
                }
            }
        }
        System.out.println("KV invariant CPU reference: states=" + visited.size()
                + ", SnapshotIsolation evaluations=" + checks.misses(1)
                + ", hits=" + checks.hits(1));
        assertEquals(34, visited.size());
        assertEquals(checks.hits(1), encodedChecks.hits(1));
        assertEquals(checks.misses(1), encodedChecks.misses(1));
        if (checks.dependencyNames(1).length > 0) {
            assertEquals(visited.size(), checks.hits(1) + checks.misses(1));
        }
    }

    private FastTool fixture(final String invariants) throws Exception {
        return load("gpu_generic_tests", "GGpuInvariantProjectionSmall", "CacheFixture",
                "INIT Init\nNEXT Next\nINVARIANTS " + invariants + "\n");
    }

    private FastTool load(final String directory, final String module,
            final String configName, final String config) throws Exception {
        final Path repository = AbstractGpuCheckedSimpleModelTest.findRepositoryRoot();
        Files.write(temporary.newFile(configName + ".cfg").toPath(), config.getBytes(StandardCharsets.US_ASCII));
        ToolIO.setUserDir(temporary.getRoot().getAbsolutePath());
        FP64.Init(80);
        return new FastTool("", module, configName, new SimpleFilenameToStream(new String[] {
                repository.resolve(directory).toString(), temporary.getRoot().getAbsolutePath()
        }), Tool.Mode.MC);
    }

    private static TLCState state(final TLCState prototype, final int x, final int y) {
        final TLCState state = prototype.copy();
        state.bind(state.getVars()[0].getName(), IntValue.gen(x));
        state.bind(state.getVars()[1].getName(), IntValue.gen(y));
        return state;
    }
}
