package tlc2.tool.gpu;

import static tlc2.tool.gpu.GpuCheckedTlaIR.*;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.Map;

/** Finds closed, single-result regions in the already resolved invariant IR. */
final class GpuCheckedInvariantReuse {
    static final int SLOTS = 8;
    private static final String MODE = "tlc.gpu.checked.invariant.reuse";
    private static final String DIAGNOSTICS = "tlc.gpu.checked.invariant.reuse.report";

    private GpuCheckedInvariantReuse() { }

    static boolean enabled() {
        return Integer.getInteger(MODE, 2) > 0;
    }

    private static final class Region {
        final int from, to, local, root, cost;
        final long reads;
        final boolean booleanResult, inLoop;
        final List<Long> signature;
        Group group;

        Region(int from, int to, int local, long reads, int cost, boolean booleanResult,
                boolean inLoop, List<Long> signature) {
            this.from = from;
            this.to = to;
            this.local = local;
            this.reads = reads;
            this.root = Long.bitCount(reads) == 1 ? Long.numberOfTrailingZeros(reads) : -1;
            this.cost = cost;
            this.booleanResult = booleanResult;
            this.inLoop = inLoop;
            this.signature = signature;
        }
    }

    private static final class Group {
        final List<Region> sites = new ArrayList<>();
        int slot = -1;

        int priority() {
            final Region region = sites.get(0);
            return region.cost * (sites.size() + (sites.stream().anyMatch(r -> r.inLoop) ? 2 : 0));
        }
    }

    static long[] rewrite(final long[] code, final List<Long> ranges, final String label) {
        if (ranges.isEmpty() || requiresCallInterpreter(code, 0, code.length)
                || invariantDependencyDescriptor(code, 0, code.length) != 0
                || incrementalFunctionInvariant(code, 0, code.length)) return code;
        final int mode = Integer.getInteger(MODE, 2);
        final boolean report = Boolean.getBoolean(DIAGNOSTICS);
        final long[] live = liveLocals(code);
        final Map<List<Long>, Group> groups = new HashMap<>();
        final Set<Long> seen = new HashSet<>();
        for (long range : ranges) {
            if (!seen.add(range)) continue;
            final Region region = analyze(code, (int)(range >>> 32), (int)range, live);
            if (region != null) {
                final Group group = groups.computeIfAbsent(region.signature, key -> new Group());
                group.sites.add(region);
                region.group = group;
            }
        }
        final List<Group> ordered = new ArrayList<>(groups.values());
        ordered.sort(Comparator.comparingInt(Group::priority).reversed()
                .thenComparingInt(g -> g.sites.get(0).from));
        final Region[] starts = new Region[code.length], ends = new Region[code.length + 1];
        final boolean[] used = new boolean[code.length];
        int count = 0;
        for (Group group : ordered) {
            final Region first = group.sites.get(0);
            final boolean repeated = group.sites.size() > 1;
            // A stage-one site must have a duplicate in the same invariant.
            if (mode == 1 && (!first.booleanResult || !repeated)) continue;
            if (mode >= 2 && !repeated && !group.sites.stream().anyMatch(r -> r.inLoop)
                    && !(mode >= 3 && first.booleanResult && first.local < 0 && first.root >= 0)) continue;
            final List<Region> selected = new ArrayList<>();
            for (Region site : group.sites) {
                if (overlaps(site, selected)) continue;
                int pc = site.from;
                while (pc < site.to && !used[pc]) pc += 2;
                if (pc == site.to) selected.add(site);
            }
            if (selected.isEmpty() || (mode == 1 && selected.size() < 2)) continue;
            group.slot = count++;
            for (Region site : selected) {
                starts[site.from] = site;
                ends[site.to] = site;
                for (int pc = site.from; pc < site.to; pc += 2) used[pc] = true;
                if (report) System.out.printf(
                        "INV_MEMO_PLAN property=%s slot=%d from=%d to=%d local=%d reads=%016x loop=%b bool=%b cross=%b%n",
                        label, group.slot, site.from, site.to, site.local, site.reads, site.inLoop,
                        site.booleanResult, crossCandidate(site, mode));
            }
            if (count == SLOTS) break;
        }
        if (count == 0) return code;
        return insertMarkers(code, starts, ends, mode);
    }

    private static boolean overlaps(Region site, List<Region> selected) {
        for (Region previous : selected) {
            if (site.from < previous.to && previous.from < site.to) return true;
        }
        return false;
    }

    private static boolean crossCandidate(Region site, int mode) {
        return mode >= 3 && site.booleanResult && site.local < 0 && site.root >= 0;
    }

    private static Region analyze(long[] code, int from, int to, long[] live) {
        if (from < 0 || to > code.length || to - from < 6) return null;
        final List<Long> signature = new ArrayList<>(to - from);
        // Local slot numbers are allocation details. Normalize internal binders
        // by encounter order and compare the free binding by its runtime root.
        final int[] boundUntil = new int[64], canonical = new int[64];
        final int[] loops = new int[64];
        int depth = 0, nextSlot = 0, external = -1, work = 0;
        long writes = 0, reads = 0;
        boolean inLoop = false;
        for (int pc = 0; pc < code.length; pc += 2) {
            final int op = (int)code[pc];
            if (!isTarget(op)) continue;
            final int target = (int)code[pc + 1];
            if ((pc < from || pc >= to) && target > from && target < to) return null;
            if (continuesLoop(op) && target <= from && pc >= to) inLoop = true;
        }
        for (int pc = from; pc < to; pc += 2) {
            final int op = (int)code[pc];
            long arg = code[pc + 1];
            if (beginsLoop(op)) {
                final int slot = (int)(arg >>> 32), target = (int)arg;
                if (slot >= 64 || slot < 0 || boundUntil[slot] > pc
                        || target <= pc || target > to || depth == loops.length) return null;
                loops[depth++] = pc;
                boundUntil[slot] = target;
                canonical[slot] = nextSlot++;
                writes |= 1L << slot;
                arg = ((long)canonical[slot] << 32) | (target - from);
                work += 12;
            } else if (continuesLoop(op)) {
                if (depth == 0) return null;
                final int begin = loops[--depth];
                if ((int)arg != begin + 2 || (int)code[begin + 1] != pc + 2
                        || nextOpcode((int)code[begin]) != op) return null;
                arg = (int)arg - from;
            } else {
                switch (op) {
                case OP_LOAD_CONST: break;
                case OP_LOAD_VAR:
                    if (arg < 0 || arg >= 64) return null;
                    reads |= 1L << arg;
                    break;
                case OP_LOAD_LOCAL:
                    if (arg < 0 || arg >= 64) return null;
                    if (pc < boundUntil[(int)arg]) {
                        arg = canonical[(int)arg];
                    } else {
                        if (external >= 0 && external != arg) return null;
                        external = (int)arg;
                        arg = -1;
                    }
                    break;
                case OP_JUMP: case OP_JUMP_IF_FALSE:
                    if (arg <= pc || arg > to) return null;
                    arg -= from;
                    break;
                case OP_MEMBER: case OP_NOT_MEMBER: case OP_SUBSETEQ:
                case OP_FCN_SET_MEMBER: case OP_POWERSET_MEMBER: case OP_FCN_POWERSET_MEMBER:
                case OP_RECORD_FIELD_MEMBER: case OP_SET_UNION: case OP_SET_INTERSECT:
                case OP_SET_DIFF: case OP_CARTESIAN: case OP_UNION: case OP_SUBSET:
                    work += 6;
                    break;
                case OP_EQ: case OP_NEQ: case OP_FCN_APPLY: case OP_RECORD_SELECT:
                case OP_RECORD_ARITY_EQ: case OP_TUPLE: case OP_SET_ENUM: case OP_INTERVAL:
                case OP_FCN_FROM_PAIRS: case OP_RECORD_ONE: case OP_RECORD_APPEND:
                    work++;
                    break;
                case OP_AND: case OP_OR: case OP_NOT: case OP_IMPLIES: case OP_EQUIV:
                case OP_ADD: case OP_SUB: case OP_MUL: case OP_DIV: case OP_MOD:
                case OP_LT: case OP_LE: case OP_GT: case OP_GE: case OP_NEG:
                case OP_DOMAIN: case OP_CARDINALITY: case OP_LEN: break;
                default: return null;
                }
            }
            signature.add((long)op);
            signature.add(arg);
        }
        // A hit skips the region's local writes, so they must be dead on exit.
        if (depth != 0 || work < 6 || (writes & live[to]) != 0
                || (external >= 0 && (writes & (1L << external)) != 0)) return null;
        final int last = (int)code[to - 2];
        final boolean booleanResult = returnsBoolean(last);
        return new Region(from, to, external, reads, work, booleanResult, inLoop, signature);
    }

    private static boolean returnsBoolean(int op) {
        switch (op) {
        case OP_MEMBER: case OP_NOT_MEMBER: case OP_SUBSETEQ: case OP_FCN_SET_MEMBER:
        case OP_POWERSET_MEMBER: case OP_FCN_POWERSET_MEMBER: case OP_RECORD_FIELD_MEMBER:
        case OP_EQ: case OP_NEQ: case OP_LT: case OP_LE: case OP_GT: case OP_GE:
        case OP_AND: case OP_OR: case OP_NOT: case OP_IMPLIES: case OP_EQUIV:
        case OP_FORALL_NEXT: case OP_EXISTS_NEXT: return true;
        default: return false;
        }
    }

    private static boolean beginsLoop(int op) {
        return nextOpcode(op) != 0;
    }

    private static int nextOpcode(int op) {
        switch (op) {
        case OP_EXISTS_BEGIN: return OP_EXISTS_NEXT;
        case OP_FORALL_BEGIN: return OP_FORALL_NEXT;
        case OP_FILTER_BEGIN: return OP_FILTER_NEXT;
        case OP_MAP_BEGIN: return OP_MAP_NEXT;
        case OP_FCN_BEGIN: return OP_FCN_NEXT;
        case OP_CHOOSE_BEGIN: return OP_CHOOSE_NEXT;
        case OP_SELECT_SEQ_BEGIN: return OP_SELECT_SEQ_NEXT;
        default: return 0;
        }
    }

    private static boolean continuesLoop(int op) {
        return beginsLoop(op - 1);
    }

    private static boolean isTarget(int op) {
        return beginsLoop(op) || continuesLoop(op) || op == OP_JUMP || op == OP_JUMP_IF_FALSE;
    }

    private static long[] liveLocals(long[] code) {
        final long[] live = new long[code.length + 1];
        boolean changed;
        do {
            changed = false;
            for (int pc = code.length - 2; pc >= 0; pc -= 2) {
                final int op = (int)code[pc];
                final long arg = code[pc + 1];
                long next = op == OP_RETURN || op == OP_JUMP ? 0 : live[pc + 2];
                if (beginsLoop(op)) next &= ~(1L << (arg >>> 32));
                if (isTarget(op)) next |= live[(int)arg];
                if (op == OP_SAVE_LOCAL || op == OP_EXCEPT_SAVE_AT) {
                    next &= ~(1L << (op == OP_SAVE_LOCAL ? arg : arg >>> 32));
                }
                if (op == OP_LOAD_LOCAL || op == OP_CHOOSE_CHECK) next |= 1L << arg;
                if (op == OP_FCN_NEXT || op == OP_FILTER_NEXT || op == OP_CHOOSE_NEXT
                        || op == OP_SELECT_SEQ_NEXT) {
                    // NEXT reads the bound element to produce a key, member or choice.
                    final int begin = (int)arg - 2;
                    if (begin >= 0 && beginsLoop((int)code[begin])) {
                        next |= 1L << (code[begin + 1] >>> 32);
                    } else {
                        return allLocalsLive(code.length);
                    }
                }
                if (next != live[pc]) {
                    live[pc] = next;
                    changed = true;
                }
            }
        } while (changed);
        return live;
    }

    private static long[] allLocalsLive(int length) {
        final long[] live = new long[length + 1];
        Arrays.fill(live, -1L);
        return live;
    }

    private static long[] insertMarkers(long[] code, Region[] starts, Region[] ends, int mode) {
        final int[] positions = new int[code.length + 1];
        int size = 0;
        for (int pc = 0; pc < code.length; pc += 2) {
            if (ends[pc] != null) size += 2;
            positions[pc] = size;
            size += starts[pc] == null ? 2 : 4;
        }
        final long[] result = Arrays.copyOf(code, size);
        Region active = null;
        int at = 0;
        for (int pc = 0; pc < code.length; pc += 2) {
            if (ends[pc] != null) {
                result[at++] = OP_INVARIANT_MEMO_END;
                result[at++] = descriptor(ends[pc], mode) | positions[ends[pc].from];
                active = null;
            }
            if (starts[pc] != null) {
                active = starts[pc];
                result[at++] = OP_INVARIANT_MEMO_BEGIN;
                result[at++] = descriptor(active, mode) | positions[active.to];
            }
            final int op = (int)code[pc];
            long arg = code[pc + 1];
            if (isTarget(op)) {
                final int target = (int)arg;
                final int relocated = positions[target] - (active != null && active.to == target ? 2 : 0);
                arg = (arg & 0xffffffff00000000L) | relocated;
            }
            result[at++] = op;
            result[at++] = arg;
        }
        return result;
    }

    private static long descriptor(Region region, int mode) {
        // The low word is the jump destination on BEGIN and the site PC on END.
        return ((long)region.group.slot << 32) | ((long)(region.local + 1) << 35)
                | ((long)(region.root + 1) << 42) | (crossCandidate(region, mode) ? 1L << 49 : 0)
                | (region.booleanResult ? 1L << 50 : 0);
    }
}
