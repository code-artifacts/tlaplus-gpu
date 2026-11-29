package tlc2.tool.gpu;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.IdentityHashMap;

import tla2sany.semantic.SymbolNode;

public final class GpuCheckedTlaIR {
    public static final int OP_LOAD_CONST = 1;
    public static final int OP_LOAD_VAR = 2;
    public static final int OP_LOAD_NEXT_VAR = 3;
    public static final int OP_EQ = 4;
    public static final int OP_MEMBER = 5;
    public static final int OP_FCN_APPLY = 6;
    public static final int OP_AND = 7;
    public static final int OP_OR = 8;
    public static final int OP_NOT = 9;
    public static final int OP_NEQ = 10;
    public static final int OP_NOT_MEMBER = 11;
    public static final int OP_IMPLIES = 12;
    public static final int OP_EQUIV = 13;
    public static final int OP_SUBSETEQ = 14;
    public static final int OP_JUMP_IF_FALSE = 15;
    public static final int OP_JUMP = 16;
    public static final int OP_RETURN = 17;
    public static final int OP_ADD = 18;
    public static final int OP_SUB = 19;
    public static final int OP_MUL = 20;
    public static final int OP_LT = 21;
    public static final int OP_LE = 22;
    public static final int OP_GT = 23;
    public static final int OP_GE = 24;
    public static final int OP_INTERVAL = 25;
    public static final int OP_NEG = 26;
    public static final int OP_DOMAIN = 27;
    public static final int OP_UNION = 28;
    public static final int OP_SUBSET = 29;
    public static final int OP_SET_UNION = 30;
    public static final int OP_SET_INTERSECT = 31;
    public static final int OP_SET_DIFF = 32;
    public static final int OP_SET_ENUM = 33;
    public static final int OP_RECORD_ONE = 34;
    public static final int OP_RECORD_APPEND = 35;
    public static final int OP_RECORD_SELECT = 36;
    public static final int OP_EXCEPT_UPDATE = 37;
    public static final int OP_RECORD_SET_ONE = 38;
    public static final int OP_RECORD_SET_APPEND = 39;
    public static final int OP_SET_OF_FCNS = 40;
    public static final int OP_LOAD_LOCAL = 41;
    public static final int OP_TUPLE = 42;
    public static final int OP_EXISTS_BEGIN = 43;
    public static final int OP_EXISTS_NEXT = 44;
    public static final int OP_FORALL_BEGIN = 45;
    public static final int OP_FORALL_NEXT = 46;
    public static final int OP_FILTER_BEGIN = 47;
    public static final int OP_FILTER_NEXT = 48;
    public static final int OP_MAP_BEGIN = 49;
    public static final int OP_MAP_NEXT = 50;
    public static final int OP_EXCEPT_SAVE_AT = 51;
    public static final int OP_SAVE_LOCAL = 52;
    public static final int OP_CHOOSE_CHECK = 53;
    public static final int OP_CHOOSE_BEGIN = 54;
    public static final int OP_CHOOSE_NEXT = 55;
    public static final int OP_FCN_BEGIN = 56;
    public static final int OP_FCN_NEXT = 57;
    public static final int OP_CARTESIAN = 58;
    public static final int OP_DIV = 59;
    public static final int OP_MOD = 60;
    public static final int OP_FCN_FROM_PAIRS = 61;
    public static final int OP_CARDINALITY = 62;
    public static final int OP_LEN = 63;
    public static final int OP_CONCAT = 64;
    public static final int OP_SELECT_SEQ_BEGIN = 65;
    public static final int OP_SELECT_SEQ_NEXT = 66;
    public static final int OP_FCN_SET_MEMBER = 67;
    public static final int OP_RECORD_ARITY_EQ = 68;
    public static final int OP_RECORD_FIELD_MEMBER = 69;
    /** Semantic-backend-only lowering of SetToSeq's injective CHOOSE. */
    public static final int OP_SET_TO_SEQ = 70;

    // Embedded subprogram ABI v1. Targets are relative to the expression program.
    public static final int OP_CALL = 71;
    public static final int OP_THUNK = 72;
    public static final int OP_BIND_ARGUMENT = 73;
    public static final int OP_FORCE_LOCAL = 74;
    public static final int OP_SUBRETURN = 75;
    public static final int OP_FUNCTION = 76;
    public static final int OP_TAILCALL = 77;
    public static final int OP_EVAL_ARGUMENT = 78;
    public static final int CALL_ABI_VERSION = 1;

    public boolean hasCalls() {
        return requiresCallInterpreter(program, 0, program.length);
    }

    static boolean requiresCallInterpreter(final long[] program, final int start, final int length) {
        // An expression owns its embedded function bodies and lazy arguments.
        for (int pc = start; pc < start + length; pc += 2) {
            final long op = program[pc];
            if (op < OP_LOAD_CONST || op >= OP_CALL) return true;
        }
        return false;
    }

    // Include attached function bodies and lazy actuals. Any opcode that can
    // access a local must be covered here as well as in the device evaluator.
    static int callLocalPrefix(final long[] program, final int start, final int length) {
        int prefix = 0;
        for (int pc = start; pc < start + length; pc += 2) {
            final long operand = program[pc + 1];
            final long op = program[pc];
            if (op < OP_LOAD_CONST || op > OP_EVAL_ARGUMENT) return 64;
            final long slot;
            switch ((int) op) {
            case OP_LOAD_LOCAL:
            case OP_SAVE_LOCAL:
            case OP_CHOOSE_CHECK:
            case OP_BIND_ARGUMENT:
            case OP_FORCE_LOCAL:
                slot = operand;
                break;
            case OP_EXISTS_BEGIN:
            case OP_FORALL_BEGIN:
            case OP_FILTER_BEGIN:
            case OP_MAP_BEGIN:
            case OP_CHOOSE_BEGIN:
            case OP_FCN_BEGIN:
            case OP_SELECT_SEQ_BEGIN:
            case OP_EXCEPT_SAVE_AT:
                slot = operand >>> 32;
                break;
            default:
                // Loop continuations only use slots established by their BEGIN.
                continue;
            }
            if (slot < 0 || slot >= 64) return 64;
            prefix = Math.max(prefix, (int) slot + 1);
        }
        return prefix;
    }

    static boolean canReuseAcrossChoices(final long[] program, final int start, final int length) {
        boolean hasWork = false;
        for (int pc = start; pc < start + length; pc += 2) {
            final long op = program[pc];
            if (op < OP_LOAD_CONST || op > OP_SET_TO_SEQ) return false;
            switch ((int) op) {
            case OP_LOAD_CONST: case OP_LOAD_VAR:
            case OP_JUMP_IF_FALSE: case OP_JUMP: case OP_RETURN:
                break;
            case OP_EQ: case OP_MEMBER: case OP_FCN_APPLY: case OP_AND:
            case OP_OR: case OP_NOT: case OP_NEQ: case OP_NOT_MEMBER:
            case OP_IMPLIES: case OP_EQUIV: case OP_SUBSETEQ:
            case OP_ADD: case OP_SUB: case OP_MUL: case OP_LT: case OP_LE:
            case OP_GT: case OP_GE: case OP_INTERVAL: case OP_NEG:
            case OP_DOMAIN: case OP_UNION: case OP_SUBSET:
            case OP_SET_UNION: case OP_SET_INTERSECT: case OP_SET_DIFF: case OP_SET_ENUM:
            case OP_RECORD_ONE: case OP_RECORD_APPEND: case OP_RECORD_SELECT:
            case OP_EXCEPT_UPDATE: case OP_RECORD_SET_ONE: case OP_RECORD_SET_APPEND:
            case OP_SET_OF_FCNS: case OP_TUPLE: case OP_CARTESIAN:
            case OP_DIV: case OP_MOD: case OP_FCN_FROM_PAIRS: case OP_CARDINALITY:
            case OP_LEN: case OP_CONCAT: case OP_FCN_SET_MEMBER:
            case OP_RECORD_ARITY_EQ: case OP_RECORD_FIELD_MEMBER:
                hasWork = true;
                break;
            default:
                // Exclude next roots, local bindings, calls and unreviewed opcodes.
                return false;
            }
        }
        return hasWork;
    }

    public static final int STATUS_OK = 0;
    public static final int STATUS_STACK_OVERFLOW = 1;
    public static final int STATUS_STACK_UNDERFLOW = 2;
    public static final int STATUS_TYPE_ERROR = 3;
    public static final int STATUS_BAD_OPCODE = 4;
    public static final int STATUS_APPLY_FAILED = 5;
    public static final int STATUS_NO_RETURN = 6;
    public static final int STATUS_HEAP_OVERFLOW = 7;
    public static final int STATUS_CHOOSE_FAILED = 8;
    public static final int STATUS_ARITHMETIC_ERROR = 9;
    public static final int STATUS_CAPACITY_EXCEEDED = 10;

    private final long[] program;
    private final long[] constantHeap;
    private final String[] variableNames;

    GpuCheckedTlaIR(final long[] program, final long[] constantHeap, final String[] variableNames) {
        this.program = program;
        this.constantHeap = constantHeap;
        this.variableNames = variableNames;
        validateCalls();
    }

    private void validateCalls() {
        if (program.length % 2 != 0) throw new IllegalArgumentException("IR has a truncated instruction");
        if (!hasCalls()) return;
        for (int pc = 0; pc < program.length; pc += 2) {
            final long op = program[pc], operand = program[pc + 1];
            if (op == OP_CALL || op == OP_TAILCALL) {
                final long target = operand & 0xffffffffL, arity = operand >>> 32;
                if (target % 2 != 0 || target + 1 >= program.length || arity > 64
                        || program[(int) target] != OP_FUNCTION
                        || (program[(int) target + 1] & ~0x10000L) != ((long) CALL_ABI_VERSION << 32 | arity))
                    throw new IllegalArgumentException("invalid recursive IR call target/version/arity at " + pc);
            } else if (op == OP_THUNK || op == OP_EVAL_ARGUMENT) {
                if (operand < 0 || operand % 2 != 0 || operand >= program.length)
                    throw new IllegalArgumentException("invalid recursive IR thunk target at " + pc);
            } else if (op == OP_BIND_ARGUMENT || op == OP_FORCE_LOCAL) {
                if (operand < 0 || operand >= 64) throw new IllegalArgumentException("invalid recursive IR local slot");
            } else if (op == OP_FUNCTION) {
                if (operand >>> 32 != CALL_ABI_VERSION || (operand & 0xffffL) > 64
                        || (operand & 0xfffe0000L) != 0)
                    throw new IllegalArgumentException("invalid recursive IR function descriptor");
            }
        }
    }
    public long[] program() {
        return program;
    }

    public long[] constantHeap() {
        return constantHeap;
    }

    public String[] variableNames() {
        return variableNames;
    }

    public EvaluationInput prepare(final CheckedValueEncoder.EncodedSemanticState current,
            final CheckedValueEncoder.EncodedSemanticState next) {
        if (!Arrays.equals(current.variableNames, variableNames) || !Arrays.equals(next.variableNames, variableNames)) {
            throw new IllegalArgumentException("IR variable order does not match encoded state variable order");
        }
        final int currentBase = 0;
        final int nextBase = current.heap.length;
        final int constBase = current.heap.length + next.heap.length;

        final long[] heap = new long[current.heap.length + next.heap.length + constantHeap.length];
        CheckedValueEncoder.copySemanticHeap(current.heap, heap, currentBase);
        CheckedValueEncoder.copySemanticHeap(next.heap, heap, nextBase);
        CheckedValueEncoder.copySemanticHeap(constantHeap, heap, constBase);

        final long[] currentRoots = new long[current.roots.length];
        final long[] nextRoots = new long[next.roots.length];
        for (int i = 0; i < current.roots.length; i++) {
            currentRoots[i] = currentBase + current.roots[i];
            nextRoots[i] = nextBase + next.roots[i];
        }

        final long[] rebasedProgram = new long[program.length];
        for (int i = 0; i < program.length; i += 2) {
            final long op = program[i];
            long operand = program[i + 1];
            if (op == OP_LOAD_CONST) {
                operand += constBase;
            }
            rebasedProgram[i] = op;
            rebasedProgram[i + 1] = operand;
        }
        return new EvaluationInput(rebasedProgram, heap, currentRoots, nextRoots);
    }

    public static final class EvaluationInput {
        public final long[] program;
        public final long[] heap;
        public final long[] currentRoots;
        public final long[] nextRoots;

        private EvaluationInput(final long[] program, final long[] heap, final long[] currentRoots, final long[] nextRoots) {
            this.program = program;
            this.heap = heap;
            this.currentRoots = currentRoots;
            this.nextRoots = nextRoots;
        }
    }

    static final class Builder {
        final ArrayList<Runnable> subprograms = new ArrayList<Runnable>();
        Object calls;
        private final ArrayList<Long> code = new ArrayList<Long>();
        private final ArrayList<Long> constants = new ArrayList<Long>();
        private final String[] variableNames;
        private final LocalSlots locals;

        Builder(final String[] variableNames) {
            this(variableNames, new LocalSlots());
        }

        Builder(final String[] variableNames, final LocalSlots locals) {
            this.variableNames = variableNames;
            this.locals = locals;
        }

        LocalSlots locals() { return locals; }

        int currentOffset() {
            return code.size();
        }

        void emit(final int op) {
            emit(op, 0L);
        }

        int emitJump(final int op) {
            final int offset = currentOffset();
            emit(op, 0L);
            return offset;
        }

        void patchOperand(final int offset, final long operand) {
            code.set(offset + 1, Long.valueOf(operand));
        }

        void emit(final int op, final long operand) {
            code.add(Long.valueOf(op));
            code.add(Long.valueOf(operand));
        }

        int addConstant(final tlc2.value.IValue value) {
            final CheckedValueEncoder.EncodedSemanticValue encoded = CheckedValueEncoder.encodeSemanticValue(value);
            return addEncodedConstant(encoded);
        }

        int addSyntheticOpaque(final String namespace, final long identity) {
            return addEncodedConstant(CheckedValueEncoder.encodeSyntheticOpaque(namespace, identity));
        }

        private int addEncodedConstant(final CheckedValueEncoder.EncodedSemanticValue encoded) {
            final int base = constants.size();
            final long[] rebased = CheckedValueEncoder.rebasedSemanticHeap(encoded.heap, base);
            for (int i = 0; i < rebased.length; i++) {
                constants.add(Long.valueOf(rebased[i]));
            }
            return base + encoded.root;
        }

        GpuCheckedTlaIR build() {
            for (int i = 0; i < subprograms.size(); i++) subprograms.get(i).run();
            final long[] program = new long[code.size()];
            for (int i = 0; i < code.size(); i++) program[i] = code.get(i).longValue();
            // A single formal forced by the leading condition is strict. Only these
            // calls may force their actual before reusing a frame. All others stay lazy.
            int enclosingFunction = -1;
            for (int pc = 0; pc + 1 < program.length; pc += 2) {
                if (program[pc] == OP_FUNCTION) enclosingFunction = pc;
                if (pc + 3 < program.length && program[pc] == OP_CALL
                        && program[pc + 2] == OP_SUBRETURN) {
                    final int target = (int) program[pc + 1];
                    if (target == enclosingFunction && target >= 0 && target + 1 < program.length
                            && pc >= 2 && program[pc - 2] == OP_THUNK
                            && program[target] == OP_FUNCTION && (program[target + 1] & 0x10000L) != 0) {
                        program[pc - 2] = OP_EVAL_ARGUMENT;
                        program[pc] = OP_TAILCALL;
                    }
                }
                if (program[pc] == OP_SUBRETURN) enclosingFunction = -1;
            }
            final long[] heap = new long[constants.size()];
            for (int i = 0; i < constants.size(); i++) heap[i] = constants.get(i).longValue();
            return new GpuCheckedTlaIR(program, heap, variableNames);
        }
    }
    /** Identity-based slots for runtime-bound TLA+ formals and EXCEPT at. */
    static final class LocalSlots {
        private static final int MAX_SLOTS = 64;
        private final IdentityHashMap<Object, Integer> slots = new IdentityHashMap<Object, Integer>();
        int slot(final Object symbol) {
            Integer existing = slots.get(symbol);
            if (existing != null) return existing.intValue();
            if (slots.size() >= MAX_SLOTS) {
                throw new UnsupportedOperationException("GPU TLA+ IR supports at most 64 runtime local bindings");
            }
            final int result = slots.size();
            slots.put(symbol, Integer.valueOf(result));
            return result;
        }
        boolean contains(final Object symbol) { return slots.containsKey(symbol); }
        int size() { return slots.size(); }
    }
}
