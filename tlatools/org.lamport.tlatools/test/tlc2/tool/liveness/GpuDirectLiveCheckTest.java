package tlc2.tool.liveness;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNull;

import java.io.File;
import java.util.Random;

import org.junit.After;
import org.junit.Before;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;

import tlc2.util.Context;

public class GpuDirectLiveCheckTest {
    private static final String[] SETTINGS = {
        "tlc.gpu.checked.live.gpu.trim", "tlc.gpu.checked.live.direct",
        "tlc.gpu.checked.live.direct.max.bytes", "tlc.gpu.checked.csr.file.grow.bytes",
        "tlc.gpu.checked.live.scc", "tlc.gpu.checked.live.trim"
    };
    private final String[] previous = new String[SETTINGS.length];

    @Rule public final TemporaryFolder temporary = new TemporaryFolder();

    @Before public void cpuReferenceMode() {
        for (int i = 0; i < SETTINGS.length; i++) previous[i] = System.getProperty(SETTINGS[i]);
        System.setProperty(SETTINGS[0], "false");
        System.setProperty(SETTINGS[1], "true");
        System.setProperty(SETTINGS[2], "67108864");
        System.setProperty(SETTINGS[3], "1048576");
    }

    @After public void restoreSettings() {
        for (int i = 0; i < SETTINGS.length; i++) {
            if (previous[i] == null) System.clearProperty(SETTINGS[i]);
            else System.setProperty(SETTINGS[i], previous[i]);
        }
    }

    @Test public void unifiedUsesCpuSccByDefaultWithoutChangingLegacyPlacement() {
        System.clearProperty("tlc.gpu.checked.live.scc");
        System.clearProperty("tlc.gpu.checked.live.trim");
        assertEquals(false, GpuDirectLiveCheck.useGpuScc(true, true));
        assertEquals(false, GpuDirectLiveCheck.useGpuTrim(true, false));
        assertEquals(true, GpuDirectLiveCheck.useGpuScc(true, false));
        assertEquals(true, GpuDirectLiveCheck.useGpuTrim(false, false));
        assertEquals(false, GpuDirectLiveCheck.useGpuScc(false, false));
    }

    @Test public void gpuTrimCanFeedCpuSccAndGpuSccRemainsExplicitlySelectable() {
        System.setProperty("tlc.gpu.checked.live.scc", "cpu");
        System.setProperty("tlc.gpu.checked.live.trim", "gpu");
        assertEquals(false, GpuDirectLiveCheck.useGpuScc(true, true));
        assertEquals(true, GpuDirectLiveCheck.useGpuTrim(true, false));
        System.setProperty("tlc.gpu.checked.live.scc", "gpu");
        assertEquals(true, GpuDirectLiveCheck.useGpuScc(true, true));
    }

    @Test public void fairnessRejectsEnabledStutteringButKeepsDisabledStuttering() throws Exception {
        final Fixture f = new Fixture(2);
        f.initial[0] = true;
        f.states[0] = 1L;
        f.targets[0] = new int[] { 1 };
        f.actions[0] = new long[] { 1L };
        f.self[0] = 0L; // Next is enabled, so synthetic stuttering is unfair.
        f.self[1] = 1L; // Next is disabled here.
        final OrderOfSolution solution = plain(1, 1,
                new PossibleErrorModel(new int[] { 0 }, new int[] { 0 }, new int[0]));
        assertCheck(f, solution, new long[0], GpuDirectLiveCheck.Result.NO_ERROR);
        f.states[1] = 1L;
        assertCheck(f, solution, new long[0], GpuDirectLiveCheck.Result.VIOLATION);
    }

    @Test public void recurrentFilteringPreservesAnInvalidPrefixEdge() throws Exception {
        final Fixture f = new Fixture(2);
        f.initial[0] = true;
        f.targets[0] = new int[] { 1 };
        f.actions[0] = new long[] { 0L };
        f.self[1] = 1L;
        final OrderOfSolution solution = plain(1, 0,
                new PossibleErrorModel(new int[0], new int[0], new int[] { 0 }));
        assertCheck(f, solution, new long[0], GpuDirectLiveCheck.Result.VIOLATION);
    }

    @Test public void ignoresUnreachableAcceptingProducts() throws Exception {
        final Fixture f = new Fixture(2);
        f.initial[0] = true;
        f.self[1] = 1L;
        final OrderOfSolution solution = plain(1, 0,
                new PossibleErrorModel(new int[] { 0 }, new int[0], new int[0]));
        assertCheck(f, solution, new long[0], GpuDirectLiveCheck.Result.NO_ERROR);
        f.targets[0] = new int[] { 1 };
        f.actions[0] = new long[] { 0L };
        assertCheck(f, solution, new long[0], GpuDirectLiveCheck.Result.VIOLATION);
    }

    @Test public void accumulatesAllStateAndActionObligationsWithinACycle() throws Exception {
        final Fixture f = new Fixture(2);
        f.initial[0] = true;
        f.states = new long[] { 1L, 2L };
        f.targets = new int[][] { { 1 }, { 0 } };
        f.actions = new long[][] { { 1L }, { 2L } };
        final OrderOfSolution solution = plain(2, 2,
                new PossibleErrorModel(new int[] { 0, 1 }, new int[] { 0, 1 }, new int[0]));
        assertCheck(f, solution, new long[0], GpuDirectLiveCheck.Result.VIOLATION);
        f.actions[1][0] = 1L;
        assertCheck(f, solution, new long[0], GpuDirectLiveCheck.Result.NO_ERROR);
    }

    @Test public void implicitSelfLoopCanAdvanceTableauAndFulfillPromises() throws Exception {
        final Fixture f = new Fixture(1);
        f.initial[0] = true;
        f.states[0] = 1L;
        final LNStateAST body = new LNStateAST(null, Context.Empty);
        body.tagExpr(1);
        final LNEven promise = new LNEven(body);
        final TBPar pending = new TBPar(1);
        pending.addElement(promise);
        final TBPar fulfilled = new TBPar(2);
        fulfilled.addElement(promise);
        fulfilled.addElement(body);
        final TBGraph tableau = tableau(new TBPar[] { pending, fulfilled },
                new int[][] { { 1 }, { 0 } }, 1);
        final OrderOfSolution solution = configure(
                new OrderOfSolution(tableau, new LNEven[] { promise }), 0, 0,
                new PossibleErrorModel(new int[0], new int[0], new int[0]));
        assertCheck(f, solution, new long[] { 0L, 1L }, GpuDirectLiveCheck.Result.VIOLATION);
        assertCheck(f, solution, new long[] { 0L, 2L }, GpuDirectLiveCheck.Result.NO_ERROR);
        final TBPar unfulfilled = new TBPar(1);
        unfulfilled.addElement(promise);
        final OrderOfSolution pendingOnly = configure(new OrderOfSolution(
                tableau(new TBPar[] { unfulfilled }, new int[][] { { 0 } }, 1),
                new LNEven[] { promise }), 0, 0,
                new PossibleErrorModel(new int[0], new int[0], new int[0]));
        assertCheck(f, pendingOnly, new long[] { 0L }, GpuDirectLiveCheck.Result.NO_ERROR);
    }

    @Test public void usesGlobalOffsetsAcrossIndependentBranches() throws Exception {
        final Fixture f = new Fixture(1);
        f.initial[0] = true;
        f.self[0] = 2L;
        final OrderOfSolution first = plain(1, 0,
                new PossibleErrorModel(new int[] { 0 }, new int[0], new int[0]));
        final OrderOfSolution second = plain(1, 0,
                new PossibleErrorModel(new int[] { 0 }, new int[0], new int[0]));
        try (GpuOffHeapCsrGraph graph = graph(f, new int[] { 0, 1, 2 },
                new int[] { 0, 0, 0 }, new long[][] { new long[0], new long[0] })) {
            assertEquals(GpuDirectLiveCheck.Result.VIOLATION,
                    GpuDirectLiveCheck.check(graph, new OrderOfSolution[] { first, second }));
        }
    }

    @Test public void dischargesOnlyObligationsRequiringACertifiedFalseAction() throws Exception {
        final Fixture f = new Fixture(1);
        f.initial[0] = true;
        f.self[0] = 1L;
        final PossibleErrorModel checked = new PossibleErrorModel(new int[] { 0 },
                new int[0], new int[0]);
        final OrderOfSolution solution = plain(1, 0, checked);
        try (GpuOffHeapCsrGraph graph = graph(f, new int[] { 0, 1 },
                new int[] { 0, 0 }, new long[][] { new long[0] })) {
            assertEquals(GpuDirectLiveCheck.Result.NO_ERROR,
                    GpuDirectLiveCheck.check(graph, new OrderOfSolution[] { solution }, 1L));
            assertEquals(GpuDirectLiveCheck.Result.VIOLATION,
                    GpuDirectLiveCheck.check(graph, new OrderOfSolution[] { solution }, 2L));
            solution.setPems(new PossibleErrorModel[] { checked,
                    new PossibleErrorModel(new int[0], new int[0], new int[0]) });
            assertEquals(GpuDirectLiveCheck.Result.VIOLATION,
                    GpuDirectLiveCheck.check(graph, new OrderOfSolution[] { solution }, 1L));
        }
    }

    @Test public void boundsSparseIdIndexesAndFallsBackOnInsufficientBudget() throws Exception {
        final Fixture f = new Fixture(2);
        f.initial[0] = true;
        f.targets[0] = new int[] { 1 };
        f.actions[0] = new long[] { 0L };
        final OrderOfSolution solution = plain(0, 0,
                new PossibleErrorModel(new int[0], new int[0], new int[0]));
        try (GpuOffHeapCsrGraph graph = graph(f, new int[] { 0, 0 },
                new int[] { 0, 0 }, new long[][] { new long[0] })) {
            assertNull(graph.directView(24L));
            assertNotNull(graph.directView(128L));
            System.setProperty(SETTINGS[2], "32");
            assertEquals(GpuDirectLiveCheck.Result.UNSUPPORTED,
                    GpuDirectLiveCheck.check(graph, new OrderOfSolution[] { solution }));
        }
    }

    @Test public void mapsDenseGpuWitnessVerticesBackToStableIds() throws Exception {
        final Fixture f = new Fixture(2);
        f.initial[0] = true;
        f.targets[0] = new int[] { 1 };
        f.actions[0] = new long[] { 0L };
        try (GpuOffHeapCsrGraph graph = graph(f, new int[] { 0, 0 },
                new int[] { 0, 0 }, new long[][] { new long[0] })) {
            final GpuOffHeapCsrGraph.DirectView view = graph.directView();
            final GpuDirectLiveCheck.Witness witness =
                    new GpuDirectLiveCheck.Witness(0, 0,
                            new int[] { 1, 1, 2, 0, 1, 2, 1 }, view);
            assertArrayEquals(new int[] {
                    stableId(0), stableId(1), stableId(0)
            }, witness.stableIds);
            assertArrayEquals(new long[] { 100L, 101L, 100L },
                    witness.fingerprints);
        }
    }

    @Test public void handlesTheHighestActionAndTableauBits() throws Exception {
        final Fixture f = new Fixture(1);
        f.initial[0] = true;
        f.self[0] = Long.MIN_VALUE;
        final TBPar[] pars = new TBPar[64];
        final int[][] next = new int[64][];
        for (int q = 0; q < 64; q++) {
            pars[q] = new TBPar();
            next[q] = new int[] { q };
        }
        final OrderOfSolution solution = configure(new OrderOfSolution(
                tableau(pars, next, 64), new LNEven[0]), 64, 0,
                new PossibleErrorModel(new int[] { 63 }, new int[0], new int[] { 63 }));
        assertCheck(f, solution, new long[64], GpuDirectLiveCheck.Result.VIOLATION);
    }

    @Test public void rejectsMalformedGpuWitnessHeaders() throws Exception {
        final Fixture f = new Fixture(1);
        f.initial[0] = true;
        try (GpuOffHeapCsrGraph graph = graph(f, new int[] { 0, 0 },
                new int[] { 0, 0 }, new long[][] { new long[0] })) {
            final int[][] packets = {
                {}, { 0 }, { 1, 0, 2, 0, 1, 1 },
                { 1, 1, 1, 0, 1, 1 }, { 1, 1, 2, -1, 1, 1, 1 },
                { 1, Integer.MAX_VALUE, 2, 0, 1, 1, 1 },
                { 1, 1, 2, 0, 1, 1 }
            };
            for (int[] packet : packets) {
                try {
                    new GpuDirectLiveCheck.Witness(0, 0, packet, graph.directView());
                    org.junit.Assert.fail("malformed device output cannot be a valid witness");
                } catch (IllegalStateException expected) {
                    assertEquals("invalid GPU semantic witness header", expected.getMessage());
                }
            }
        }
    }

    @Test public void agreesWithFullProductTransitiveClosureOnRandomGraphs() throws Exception {
        final Random random = new Random(70390421L);
        for (int sample = 0; sample < 240; sample++) {
            final Fixture f = new Fixture(1 + random.nextInt(5));
            for (int v = 0; v < f.size(); v++) {
                f.initial[v] = random.nextBoolean();
                f.states[v] = random.nextInt(4);
                f.presence[v] = (byte) random.nextInt(2);
                f.self[v] = random.nextInt(4);
                f.targets[v] = new int[f.size() == 1 ? 0 : random.nextInt(f.size() + 1)];
                f.actions[v] = new long[f.targets[v].length];
                final long[] pairLabels = new long[f.size()];
                for (int t = 0; t < f.size(); t++) pairLabels[t] = random.nextInt(4);
                for (int e = 0; e < f.targets[v].length; e++) {
                    int target = random.nextInt(f.size() - 1);
                    if (target >= v) target++;
                    f.targets[v][e] = target;
                    f.actions[v][e] = pairLabels[target];
                }
            }
            f.initial[0] = true;
            final boolean hasTableau = random.nextBoolean();
            final int width = hasTableau ? 1 + random.nextInt(4) : 1;
            final int promiseCount = hasTableau ? random.nextInt(3) : 0;
            final LNEven[] promises = new LNEven[promiseCount];
            for (int p = 0; p < promiseCount; p++) {
                final LNStateAST body = new LNStateAST(null, Context.Empty);
                body.tagExpr(p + 1);
                promises[p] = new LNEven(body);
            }
            final TBPar[] pars = new TBPar[width];
            final int[][] next = new int[width][];
            final long[] masks = new long[hasTableau ? width : 0];
            for (int q = 0; q < width; q++) {
                pars[q] = new TBPar();
                for (LNEven promise : promises) {
                    if (random.nextBoolean()) {
                        pars[q].addElement(promise);
                        if (random.nextBoolean()) pars[q].addElement(promise.getBody());
                    }
                }
                next[q] = new int[random.nextInt(width + 1)];
                for (int i = 0; i < next[q].length; i++) next[q][i] = random.nextInt(width);
                if (hasTableau) masks[q] = random.nextInt(4);
            }
            final PossibleErrorModel[] pems = new PossibleErrorModel[1 + random.nextInt(3)];
            for (int p = 0; p < pems.length; p++) {
                pems[p] = new PossibleErrorModel(indexes(random.nextInt(4)),
                        indexes(random.nextInt(4)), indexes(random.nextInt(4)));
            }
            final OrderOfSolution solution = configure(new OrderOfSolution(
                    hasTableau ? tableau(pars, next, 1 + random.nextInt(width)) : null,
                    promises), 2, 2, pems);
            assertCheck(f, solution, masks, reference(f, solution, masks));
        }
    }

    private void assertCheck(final Fixture f, final OrderOfSolution solution,
            final long[] masks, final GpuDirectLiveCheck.Result expected) throws Exception {
        long tableauBits = 0L;
        for (long mask : masks) tableauBits |= mask;
        final int stateCount = Math.max(solution.getCheckState().length,
                Long.SIZE - Long.numberOfLeadingZeros(tableauBits));
        try (GpuOffHeapCsrGraph graph = graph(f,
                new int[] { 0, solution.getCheckAction().length },
                new int[] { 0, stateCount }, new long[][] { masks })) {
            assertEquals(expected, GpuDirectLiveCheck.check(graph, new OrderOfSolution[] { solution }));
        }
    }

    private GpuOffHeapCsrGraph graph(final Fixture f, final int[] actions,
            final int[] states, final long[][] masks) throws Exception {
        final File directory = temporary.newFolder();
        final GpuOffHeapCsrGraph graph = new GpuOffHeapCsrGraph(
                directory.getAbsolutePath(), actions, states, masks);
        for (int source = 0; source < f.size(); source++) {
            final int[] targets = new int[f.targets[source].length];
            for (int edge = 0; edge < targets.length; edge++) targets[edge] = stableId(f.targets[source][edge]);
            graph.append(GpuOffHeapCsrGraphTest.packet(
                    new long[] { source + 100L }, new int[] { stableId(source) },
                    new long[] { f.states[source] }, new long[] { f.self[source] },
                    new byte[] { f.presence[source] }, new int[] { 0, targets.length },
                    targets, f.actions[source]), f.initial[source] ? 0 : 1);
        }
        return graph;
    }

    private static int stableId(final int vertex) { return 100000003 + vertex * 73; }

    private static OrderOfSolution plain(final int actions, final int states,
            final PossibleErrorModel... pems) {
        return configure(new OrderOfSolution(new LNEven[0]), actions, states, pems);
    }

    private static OrderOfSolution configure(final OrderOfSolution solution,
            final int actions, final int states, final PossibleErrorModel... pems) {
        final LiveExprNode[] actionChecks = new LiveExprNode[actions];
        final LiveExprNode[] stateChecks = new LiveExprNode[states];
        java.util.Arrays.fill(actionChecks, LNBool.TRUE);
        java.util.Arrays.fill(stateChecks, LNBool.TRUE);
        solution.setCheckAction(actionChecks);
        solution.setCheckState(stateChecks);
        solution.setPems(pems);
        return solution;
    }

    private static TBGraph tableau(final TBPar[] pars, final int[][] next, final int initialCount) {
        final TBGraph graph = new TBGraph();
        for (int q = 0; q < pars.length; q++) {
            final TBGraphNode node = new TBGraphNode(pars[q]);
            node.setIndex(q);
            graph.addElement(node);
        }
        graph.setInitCnt(initialCount);
        for (int q = 0; q < pars.length; q++) {
            for (int target : next[q]) graph.getNode(q).nexts.addElement(graph.getNode(target));
        }
        return graph;
    }

    private static int[] indexes(final int bits) {
        if (bits == 3) return new int[] { 0, 1 };
        if (bits == 0) return new int[0];
        return new int[] { bits == 1 ? 0 : 1 };
    }

    private static long mask(final int[] indexes) {
        long result = 0L;
        for (int index : indexes) result |= 1L << index;
        return result;
    }

    // Independent oracle: materialize the entire reachable product and use
    // transitive closure for SCC membership, without any trim or Tarjan code.
    private static GpuDirectLiveCheck.Result reference(final Fixture f,
            final OrderOfSolution solution, final long[] masks) {
        final TBGraph tableau = solution.getTableau();
        final int width = tableau == null ? 1 : tableau.size();
        final int n = f.size() * width;
        final boolean[][] edges = new boolean[n][n];
        final long[][] actions = new long[n][n];
        for (int v = 0; v < f.size(); v++) for (int q = 0; q < width; q++) {
            if (tableau != null && (f.states[v] & masks[q]) != masks[q]) continue;
            final int source = v * width + q;
            for (int e = 0; e <= f.targets[v].length; e++) {
                if (e == f.targets[v].length && f.presence[v] == 0) continue;
                final int target = e == f.targets[v].length ? v : f.targets[v][e];
                final long label = e == f.targets[v].length ? f.self[v] : f.actions[v][e];
                final int degree = tableau == null ? 1 : tableau.getNode(q).nextSize();
                for (int t = 0; t < degree; t++) {
                    final int r = tableau == null ? 0 : tableau.getNode(q).nextAt(t).getIndex();
                    if (tableau != null && (f.states[target] & masks[r]) != masks[r]) continue;
                    edges[source][target * width + r] = true;
                    actions[source][target * width + r] |= label;
                }
            }
        }
        final boolean[][] full = closure(edges);
        final boolean[] reachable = new boolean[n];
        final int init = tableau == null ? 1 : tableau.getInitCnt();
        for (int v = 0; v < f.size(); v++) if (f.initial[v]) for (int q = 0; q < init; q++) {
            if (tableau != null && (f.states[v] & masks[q]) != masks[q]) continue;
            reachable[v * width + q] = true;
            for (int t = 0; t < n; t++) reachable[t] |= full[v * width + q][t];
        }
        for (PossibleErrorModel pem : solution.getPems()) {
            final long ea = mask(pem.EAAction);
            final boolean[][] allowed = new boolean[n][n];
            for (int s = 0; s < n; s++) for (int t = 0; t < n; t++) {
                allowed[s][t] = edges[s][t] && (actions[s][t] & ea) == ea;
            }
            final boolean[][] connected = closure(allowed);
            for (int root = 0; root < n; root++) {
                if (!reachable[root] || !connected[root][root]) continue;
                long state = 0L, action = 0L, promise = 0L;
                for (int s = 0; s < n; s++) {
                    if (!connected[root][s] || !connected[s][root]) continue;
                    state |= f.states[s / width];
                    for (int p = 0; p < solution.getPromises().length; p++) {
                        if (tableau.getNode(s % width).getPar().isFulfilling(solution.getPromises()[p])) {
                            promise |= 1L << p;
                        }
                    }
                    for (int t = 0; t < n; t++) {
                        if (allowed[s][t] && connected[root][t] && connected[t][root]) action |= actions[s][t];
                    }
                }
                final long allPromises = (1L << solution.getPromises().length) - 1L;
                if ((state & mask(pem.AEState)) == mask(pem.AEState)
                        && (action & mask(pem.AEAction)) == mask(pem.AEAction)
                        && (promise & allPromises) == allPromises) return GpuDirectLiveCheck.Result.VIOLATION;
            }
        }
        return GpuDirectLiveCheck.Result.NO_ERROR;
    }

    private static boolean[][] closure(final boolean[][] edges) {
        final boolean[][] result = new boolean[edges.length][];
        for (int i = 0; i < edges.length; i++) result[i] = edges[i].clone();
        for (int k = 0; k < edges.length; k++) for (int i = 0; i < edges.length; i++) {
            if (!result[i][k]) continue;
            for (int j = 0; j < edges.length; j++) result[i][j] |= result[k][j];
        }
        return result;
    }

    private static final class Fixture {
        long[] states, self;
        final boolean[] initial;
        final byte[] presence;
        int[][] targets;
        long[][] actions;

        Fixture(final int vertices) {
            states = new long[vertices];
            self = new long[vertices];
            initial = new boolean[vertices];
            presence = new byte[vertices];
            java.util.Arrays.fill(presence, (byte) 1);
            targets = new int[vertices][];
            actions = new long[vertices][];
            for (int v = 0; v < vertices; v++) {
                targets[v] = new int[0];
                actions[v] = new long[0];
            }
        }

        int size() { return states.length; }
    }
}
