// Shared IR evaluator body, included for the plain and recursive entry points.
// Intentionally has no include guard. GPU_TLA_EVAL_CALLS is a compile-time flag.
{
    GpuTlaEvalSlot stack[256];
    int sp = 0;
    GpuTlaLoopFrame loops[64];
    int loopSp = 0;
    int pc = 0;
#if GPU_TLA_EVAL_CALLS
    GpuTlaCallStorage<true> callStorage;
    long long* originalLocals = localRoots;
#endif
#if GPU_TLA_EVAL_CALLS
    {
        const int lane = blockIdx.x * blockDim.x + threadIdx.x;
        if (lane < 0 || lane >= dCallScratchCount || dCallScratch == NULL) return GPU_TLA_IR_STATUS_CAPACITY_EXCEEDED;
        callStorage.state = dCallScratch + lane;
        if (localCount < 0 || localCount > 64 || localRoots == NULL) return GPU_TLA_IR_STATUS_TYPE_ERROR;
        callStorage.state->depth = 0; callStorage.state->thunkTop = 0;
        gpuTlaCopyCallLocals(callStorage.state->locals[0], localRoots, copiedLocalCount);
        localRoots = callStorage.state->locals[0];
    }
#endif

    while (pc + 1 < programLen) {
        const int op = (int) program[pc];
#ifdef TLC_INVARIANT_DIAGNOSTICS
        if (heapWords < 0 && op >= 0 && op < diagnosticOpcodes) {
            auto* arena = reinterpret_cast<InvariantArena*>(heapTop);
            arena->opcode = op;
            if (arena->ordinal < diagnosticOrdinals) {
                atomicAdd(&invariantMetrics[arena->ordinal][op].calls, 1ULL);
                if (arena->memoSlot >= 0 && op != GPU_TLA_IR_INVARIANT_MEMO_END) {
                    auto& metric = invariantMemoMetrics[arena->ordinal][arena->memoSlot];
                    atomicAdd(&metric.instructions, 1ULL);
                    if (op == GPU_TLA_IR_EXISTS_NEXT || op == GPU_TLA_IR_FORALL_NEXT
                            || op == GPU_TLA_IR_FILTER_NEXT || op == GPU_TLA_IR_MAP_NEXT
                            || op == GPU_TLA_IR_FCN_NEXT || op == GPU_TLA_IR_CHOOSE_NEXT
                            || op == GPU_TLA_IR_SELECT_SEQ_NEXT) atomicAdd(&metric.elements, 1ULL);
                    if (op == GPU_TLA_IR_TUPLE || op == GPU_TLA_IR_SET_ENUM
                            || op == GPU_TLA_IR_SUBSET
                            || op == GPU_TLA_IR_MAP_BEGIN || op == GPU_TLA_IR_FILTER_BEGIN)
                        atomicAdd(&metric.constructors, 1ULL);
                }
            }
        }
#endif
        const long long operand = program[pc + 1];
        GpuTlaEvalSlot a;
        GpuTlaEvalSlot b;
        GpuTlaEvalSlot c;
        bool ab;
        bool bb;

#if GPU_TLA_EVAL_CALLS
        {
            if (op >= GPU_TLA_IR_CALL && op <= GPU_TLA_IR_EVAL_ARGUMENT) {
                switch (op) {
        case GPU_TLA_IR_FUNCTION:
            if constexpr (false) return GPU_TLA_IR_STATUS_BAD_OPCODE;
            if ((unsigned long long) operand >> 32 != 1ULL) return GPU_TLA_IR_STATUS_BAD_OPCODE;
            pc += 2;
            break;
        case GPU_TLA_IR_THUNK:
            if constexpr (true) {
                if (operand < 0 || operand >= programLen || operand % 2) return GPU_TLA_IR_STATUS_BAD_OPCODE;
                if (callStorage.state->thunkTop >= GpuTlaCallData::THUNKS) return GPU_TLA_IR_STATUS_CAPACITY_EXCEEDED;
                const int id = callStorage.state->thunkTop++;
                callStorage.state->thunks[id].entry = (int) operand;
                callStorage.state->thunks[id].environment = callStorage.state->depth;
                callStorage.state->thunks[id].ready = 0;
                a = gpuTlaBoolSlot(false); a.kind = 2; a.ref.offset = id;
                if (!gpuTlaPush(stack, &sp, a)) return GPU_TLA_IR_STATUS_STACK_OVERFLOW;
                pc += 2;
                break;
            } else return GPU_TLA_IR_STATUS_BAD_OPCODE;
        case GPU_TLA_IR_EVAL_ARGUMENT:
            if constexpr (true) {
                if (operand < 0 || operand >= programLen || operand % 2) return GPU_TLA_IR_STATUS_BAD_OPCODE;
                if (callStorage.state->depth + 1 >= GpuTlaCallData::FRAMES) return GPU_TLA_IR_STATUS_CAPACITY_EXCEEDED;
                const int child = callStorage.state->depth + 1;
                callStorage.state->returnPc[child] = pc + 2; callStorage.state->operandBase[child] = sp;
                callStorage.state->loopBase[child] = loopSp; callStorage.state->reclaimThunks[child] = callStorage.state->thunkTop;
                callStorage.state->forceId[child] = -1;
                gpuTlaCopyCallLocals(callStorage.state->locals[child], localRoots, copiedLocalCount);
                callStorage.state->depth = child; localRoots = callStorage.state->locals[child]; pc = (int) operand;
                break;
            } else return GPU_TLA_IR_STATUS_BAD_OPCODE;
        case GPU_TLA_IR_TAILCALL:
            if constexpr (true) {
                const int target = (int) (unsigned int) operand;
                if (callStorage.state->depth <= 0 || ((unsigned long long) operand >> 32) != 1ULL
                        || target < 0 || target + 1 >= programLen || target % 2
                        || program[target] != GPU_TLA_IR_FUNCTION
                        || program[target + 1] != ((1LL << 32) | 0x10001LL)
                        || sp != callStorage.state->operandBase[callStorage.state->depth] + 1)
                    return GPU_TLA_IR_STATUS_BAD_OPCODE;
                if (stack[sp - 1].kind == 2) return GPU_TLA_IR_STATUS_TYPE_ERROR;
                const int materialized = gpuTlaMaterializeSlot(&stack[sp - 1], heap, heapTop, heapWords);
                if (materialized != GPU_TLA_IR_STATUS_OK) return materialized;
                callStorage.state->thunkTop = callStorage.state->reclaimThunks[callStorage.state->depth];
                loopSp = callStorage.state->loopBase[callStorage.state->depth]; pc = target;
                break;
            } else return GPU_TLA_IR_STATUS_BAD_OPCODE;
        case GPU_TLA_IR_CALL:
            if constexpr (true) {
                const int target = (int) (unsigned int) operand;
                const int argc = (int) ((unsigned long long) operand >> 32);
                if (target < 0 || target + 1 >= programLen || target % 2 || argc < 0 || argc > sp
                        || program[target] != GPU_TLA_IR_FUNCTION || (program[target + 1] & ~0x10000LL) != ((1LL << 32) | argc))
                    return GPU_TLA_IR_STATUS_BAD_OPCODE;
                if (callStorage.state->depth + 1 >= GpuTlaCallData::FRAMES) return GPU_TLA_IR_STATUS_CAPACITY_EXCEEDED;
                int reclaim = callStorage.state->thunkTop;
                for (int i = sp - argc; i < sp; i++) {
                    if (stack[i].kind != 2 || stack[i].ref.offset < 0 || stack[i].ref.offset >= callStorage.state->thunkTop)
                        return GPU_TLA_IR_STATUS_TYPE_ERROR;
                    if (stack[i].ref.offset < reclaim) reclaim = stack[i].ref.offset;
                }
                const int child = callStorage.state->depth + 1;
                callStorage.state->returnPc[child] = pc + 2; callStorage.state->operandBase[child] = sp - argc;
                callStorage.state->loopBase[child] = loopSp; callStorage.state->reclaimThunks[child] = reclaim; callStorage.state->forceId[child] = -1;
                gpuTlaCopyCallLocals(callStorage.state->locals[child], localRoots, copiedLocalCount);
                callStorage.state->depth = child; localRoots = callStorage.state->locals[child]; pc = target;
                break;
            } else return GPU_TLA_IR_STATUS_BAD_OPCODE;
        case GPU_TLA_IR_BIND_ARGUMENT:
            if constexpr (true) {
                if (operand < 0 || operand >= localCount || !gpuTlaPop(stack, &sp, &a)) return GPU_TLA_IR_STATUS_TYPE_ERROR;
                if (a.kind == 0) localRoots[(int) operand] = a.ref.offset;
                else if (a.kind == 2 && a.ref.offset >= 0 && a.ref.offset < callStorage.state->thunkTop)
                    localRoots[(int) operand] = -2LL - a.ref.offset;
                else return GPU_TLA_IR_STATUS_TYPE_ERROR;
                pc += 2; break;
            } else return GPU_TLA_IR_STATUS_BAD_OPCODE;
        case GPU_TLA_IR_FORCE_LOCAL:
            if constexpr (true) {
                if (operand < 0 || operand >= localCount || localRoots[(int) operand] == -1LL)
                    return GPU_TLA_IR_STATUS_TYPE_ERROR;
                const long long binding = localRoots[(int) operand];
                if (binding >= 0) {
                    if (!gpuTlaPush(stack, &sp, gpuTlaRefSlot(heap, (int) binding))) return GPU_TLA_IR_STATUS_STACK_OVERFLOW;
                    pc += 2; break;
                }
                const long long id64 = -2LL - binding;
                if (id64 < 0 || id64 >= callStorage.state->thunkTop) return GPU_TLA_IR_STATUS_TYPE_ERROR;
                const int id = (int) id64;
                if (callStorage.state->thunks[id].ready) {
                    if (!gpuTlaPush(stack, &sp, callStorage.state->thunks[id].value)) return GPU_TLA_IR_STATUS_STACK_OVERFLOW;
                    pc += 2; break;
                }
                if (callStorage.state->depth + 1 >= GpuTlaCallData::FRAMES) return GPU_TLA_IR_STATUS_CAPACITY_EXCEEDED;
                const int parent = callStorage.state->thunks[id].environment, child = callStorage.state->depth + 1;
                if (parent < 0 || parent > callStorage.state->depth) return GPU_TLA_IR_STATUS_TYPE_ERROR;
                callStorage.state->returnPc[child] = pc + 2; callStorage.state->operandBase[child] = sp;
                callStorage.state->loopBase[child] = loopSp; callStorage.state->reclaimThunks[child] = callStorage.state->thunkTop; callStorage.state->forceId[child] = id;
                gpuTlaCopyCallLocals(callStorage.state->locals[child], callStorage.state->locals[parent], copiedLocalCount);
                callStorage.state->depth = child; localRoots = callStorage.state->locals[child]; pc = callStorage.state->thunks[id].entry;
                break;
            } else return GPU_TLA_IR_STATUS_BAD_OPCODE;
        case GPU_TLA_IR_SUBRETURN:
            if constexpr (true) {
                if (callStorage.state->depth <= 0 || !gpuTlaPop(stack, &sp, &a) || a.kind == 2)
                    return GPU_TLA_IR_STATUS_STACK_UNDERFLOW;
                const int child = callStorage.state->depth;
                if (sp != callStorage.state->operandBase[child]) return GPU_TLA_IR_STATUS_STACK_UNDERFLOW;
                const int force = callStorage.state->forceId[child];
                if (force >= 0) { callStorage.state->thunks[force].value = a; callStorage.state->thunks[force].ready = 1; }
                pc = callStorage.state->returnPc[child]; loopSp = callStorage.state->loopBase[child];
                callStorage.state->thunkTop = callStorage.state->reclaimThunks[child];
                --callStorage.state->depth; localRoots = callStorage.state->locals[callStorage.state->depth];
                if (!gpuTlaPush(stack, &sp, a)) return GPU_TLA_IR_STATUS_STACK_OVERFLOW;
                break;
            } else return GPU_TLA_IR_STATUS_BAD_OPCODE;
                default: return GPU_TLA_IR_STATUS_BAD_OPCODE;
                }
                continue;
            }
        }
#endif
        switch (op) {
        case GPU_TLA_IR_LOAD_CONST:
            if (!gpuTlaPush(stack, &sp, gpuTlaRefSlot(heap, (int) operand))) return GPU_TLA_IR_STATUS_STACK_OVERFLOW;
            pc += 2;
            break;
        case GPU_TLA_IR_LOAD_VAR:
            if (operand < 0 || operand >= varCount) return GPU_TLA_IR_STATUS_TYPE_ERROR;
            if (!gpuTlaPush(stack, &sp, gpuTlaRefSlot(heap, (int) currentRoots[operand]))) return GPU_TLA_IR_STATUS_STACK_OVERFLOW;
            pc += 2;
            break;
        case GPU_TLA_IR_LOAD_NEXT_VAR:
            if (operand < 0 || operand >= varCount) return GPU_TLA_IR_STATUS_TYPE_ERROR;
            if (!gpuTlaPush(stack, &sp, gpuTlaRefSlot(heap, (int) nextRoots[operand]))) return GPU_TLA_IR_STATUS_STACK_OVERFLOW;
            pc += 2;
            break;
#ifdef TLC_RUST_IR
        case GPU_TLA_IR_CACHED_PAIR_MEMBER: {
            // On a memo miss execute the original LOAD_LOCAL and its unchanged tail.
            // A hit has exactly the operands of the unfused TUPLE, APPLY and MEMBER.
            if (heapWords < 0 && localRoots && sp <= 253) {
                const auto descriptor = (unsigned long long)program[pc+7];
                const int site = (descriptor >> 32) & 7;
                const int end = (int)descriptor;
                const int x = (int)operand, y = (int)program[pc+3], k = (int)program[end+1];
                auto* arena = reinterpret_cast<InvariantArena*>(heapTop);
                if ((arena->expressionValid & (1 << site)) && arena->expressionKeys[site] == -1
                        && arena->expressionValues[site] >= 0 && x < localCount && y < localCount
                        && k < localCount && localRoots[x] >= 0 && localRoots[y] >= 0 && localRoots[k] >= 0) {
                    const GpuTlaValueRef f{heap, arena->expressionValues[site]}, key{heap, (int)localRoots[k]};
                    GpuTlaValueRef set;
                    if (gpuTlaFcnApply(f, key, &set) && gpuTlaTag(gpuTlaHeader(set)) == GPU_TLA_TAG_SET_ENUM) {
                        const GpuTlaValueRef left{heap,(int)localRoots[x]}, right{heap,(int)localRoots[y]};
                        const int n = gpuTlaArity(gpuTlaHeader(set));
                        bool hit = false, supported = true;
                        for (int i=0; i<n && !hit; ++i) {
                            const auto elem = gpuTlaChild(set,i);
                            if (gpuTlaTag(gpuTlaHeader(elem)) != GPU_TLA_TAG_TUPLE) { supported = false; break; }
                            hit = gpuTlaArity(gpuTlaHeader(elem)) == 2
                                && gpuTlaEqualsDispatch(left,gpuTlaChild(elem,0))
                                && gpuTlaEqualsDispatch(right,gpuTlaChild(elem,1));
                        }
                        if (supported) {
#ifdef TLC_VERIFY_RUST_IR
                            // Replay the unfused operation on these very same heap values.
                            const int elems[2] = {left.offset, right.offset};
                            GpuTlaValueRef original;
                            if (!gpuTlaAllocTuple(heap, heapTop, heapWords, elems, 2, &original))
                                return GPU_TLA_IR_STATUS_HEAP_OVERFLOW;
                            const bool expected = gpuTlaMember(original, set);
                            if (expected != hit) return GPU_TLA_IR_STATUS_BAD_OPCODE;
                            if (atomicAdd(&rustPairSamples[hit], 1U) < 250U)
                                printf("RUST_PAIR_REPLAY pc=%d left=%d right=%d set=%d expected=%d actual=%d\n",
                                        pc, left.offset, right.offset, set.offset, expected, hit);
#endif
                            stack[sp++] = gpuTlaBoolSlot(hit);
                            pc = end + 6;
                            break;
                        }
                    }
                }
            }
        }
        [[fallthrough]];
#endif
        case GPU_TLA_IR_LOAD_LOCAL:
            if (operand < 0 || operand >= localCount || localRoots == NULL || localRoots[(int) operand] < 0) return GPU_TLA_IR_STATUS_TYPE_ERROR;
            if (!gpuTlaPush(stack, &sp, gpuTlaRefSlot(heap, (int) localRoots[(int) operand]))) return GPU_TLA_IR_STATUS_STACK_OVERFLOW;
            pc += 2;
            break;
        case GPU_TLA_IR_SAVE_LOCAL:
            if (operand < 0 || operand >= localCount || localRoots == NULL) return GPU_TLA_IR_STATUS_TYPE_ERROR;
            if (!gpuTlaPop(stack, &sp, &a)) return GPU_TLA_IR_STATUS_STACK_UNDERFLOW;
            if (a.kind != 0) return GPU_TLA_IR_STATUS_TYPE_ERROR;
            localRoots[(int) operand] = (long long) a.ref.offset;
            pc += 2;
            break;
        case GPU_TLA_IR_CHOOSE_CHECK:
            if (operand < 0 || operand >= localCount || localRoots == NULL
                    || localRoots[(int) operand] < 0) return GPU_TLA_IR_STATUS_TYPE_ERROR;
            if (!gpuTlaPop(stack, &sp, &a)) return GPU_TLA_IR_STATUS_STACK_UNDERFLOW;
            if (!gpuTlaSlotToBool(a, &ab)) return GPU_TLA_IR_STATUS_TYPE_ERROR;
            if (!ab) return GPU_TLA_IR_STATUS_CHOOSE_FAILED;
            if (!gpuTlaPush(stack, &sp,
                    gpuTlaRefSlot(heap, (int) localRoots[(int) operand]))) {
                return GPU_TLA_IR_STATUS_STACK_OVERFLOW;
            }
            pc += 2;
            break;
        case GPU_TLA_IR_EQ:
            if (!gpuTlaPop(stack, &sp, &b) || !gpuTlaPop(stack, &sp, &a)) return GPU_TLA_IR_STATUS_STACK_UNDERFLOW;
            {
                const int leftStatus = gpuTlaMaterializeSlot(&a, heap, heapTop, heapWords);
                if (leftStatus != GPU_TLA_IR_STATUS_OK) return leftStatus;
                const int rightStatus = gpuTlaMaterializeSlot(&b, heap, heapTop, heapWords);
                if (rightStatus != GPU_TLA_IR_STATUS_OK) return rightStatus;
                const bool equal = gpuTlaEqualsDispatch(a.ref, b.ref);
                if (!gpuTlaPush(stack, &sp, gpuTlaBoolSlot(equal))) return GPU_TLA_IR_STATUS_STACK_OVERFLOW;
            }
            pc += 2;
            break;
        case GPU_TLA_IR_NEQ:
            if (!gpuTlaPop(stack, &sp, &b) || !gpuTlaPop(stack, &sp, &a)) return GPU_TLA_IR_STATUS_STACK_UNDERFLOW;
            {
                const int leftStatus = gpuTlaMaterializeSlot(&a, heap, heapTop, heapWords);
                if (leftStatus != GPU_TLA_IR_STATUS_OK) return leftStatus;
                const int rightStatus = gpuTlaMaterializeSlot(&b, heap, heapTop, heapWords);
                if (rightStatus != GPU_TLA_IR_STATUS_OK) return rightStatus;
                const bool equal = gpuTlaEqualsDispatch(a.ref, b.ref);
                if (!gpuTlaPush(stack, &sp, gpuTlaBoolSlot(!equal))) return GPU_TLA_IR_STATUS_STACK_OVERFLOW;
            }
            pc += 2;
            break;
        case GPU_TLA_IR_MEMBER:
            if (!gpuTlaPop(stack, &sp, &b) || !gpuTlaPop(stack, &sp, &a)) return GPU_TLA_IR_STATUS_STACK_UNDERFLOW;
            if (a.kind != 0 || b.kind != 0) return GPU_TLA_IR_STATUS_TYPE_ERROR;
            if (!gpuTlaPush(stack, &sp, gpuTlaBoolSlot(gpuTlaMember(a.ref, b.ref)))) return GPU_TLA_IR_STATUS_STACK_OVERFLOW;
            pc += 2;
            break;
        case GPU_TLA_IR_POWERSET_MEMBER:
        case GPU_TLA_IR_FCN_POWERSET_MEMBER: {
            const bool function = op == GPU_TLA_IR_FCN_POWERSET_MEMBER;
            if (!gpuTlaPop(stack, &sp, &c) || !gpuTlaPop(stack, &sp, &b)
                    || (function && !gpuTlaPop(stack, &sp, &a))) return GPU_TLA_IR_STATUS_STACK_UNDERFLOW;
            if (b.kind != 0 || c.kind != 0 || (function && a.kind != 0)) return GPU_TLA_IR_STATUS_TYPE_ERROR;
            const int status = gpuTlaPowersetBaseStatus(c.ref);
            if (status != GPU_TLA_IR_STATUS_OK) return status;
            const bool member = function ? gpuTlaFunctionInSet<true>(a.ref, b.ref, c.ref)
                    : gpuTlaPowersetMember(b.ref, c.ref);
            if (!gpuTlaPush(stack, &sp, gpuTlaBoolSlot(member))) return GPU_TLA_IR_STATUS_STACK_OVERFLOW;
            pc += 2;
            break;
        }
        case GPU_TLA_IR_FCN_SET_MEMBER:
            if (!gpuTlaPop(stack, &sp, &c) || !gpuTlaPop(stack, &sp, &b)
                    || !gpuTlaPop(stack, &sp, &a)) return GPU_TLA_IR_STATUS_STACK_UNDERFLOW;
            if (a.kind != 0 || b.kind != 0 || c.kind != 0) return GPU_TLA_IR_STATUS_TYPE_ERROR;
            if (!gpuTlaPush(stack, &sp,
                    gpuTlaBoolSlot(gpuTlaFunctionInSet(a.ref, b.ref, c.ref)))) {
                return GPU_TLA_IR_STATUS_STACK_OVERFLOW;
            }
            pc += 2;
            break;
        case GPU_TLA_IR_RECORD_ARITY_EQ:
            if (!gpuTlaPop(stack, &sp, &a)) return GPU_TLA_IR_STATUS_STACK_UNDERFLOW;
            if (a.kind != 0 || operand < 0 || operand > 0x00ffffffLL) {
                return GPU_TLA_IR_STATUS_TYPE_ERROR;
            }
            {
                const auto header = gpuTlaHeader(a.ref);
                const int tag = gpuTlaTag(header);
                const bool record = tag == GPU_TLA_TAG_RECORD
                        || (dSemanticIdentityMode == GPU_IDENTITY_NEW_LEGACY64
                            && ((tag == GPU_TLA_TAG_FCN_RCD && gpuTlaAux(header) == GPU_TLA_FCN_DOMAIN_EXPLICIT)
                                || (tag == GPU_TLA_TAG_TUPLE && operand == 0)));
                if (!gpuTlaPush(stack, &sp, gpuTlaBoolSlot(record && gpuTlaArity(header) == (int)operand))) {
                    return GPU_TLA_IR_STATUS_STACK_OVERFLOW;
                }
            }
            pc += 2;
            break;
        case GPU_TLA_IR_RECORD_FIELD_MEMBER:
            if (!gpuTlaPop(stack, &sp, &b) || !gpuTlaPop(stack, &sp, &a)) {
                return GPU_TLA_IR_STATUS_STACK_UNDERFLOW;
            }
            if (a.kind != 0 || b.kind != 0) return GPU_TLA_IR_STATUS_TYPE_ERROR;
            {
                GpuTlaValueRef value;
                const bool member = gpuTlaRecordSelectByField(a.ref, operand, &value)
                        && gpuTlaMember(value, b.ref);
                if (!gpuTlaPush(stack, &sp, gpuTlaBoolSlot(member))) {
                    return GPU_TLA_IR_STATUS_STACK_OVERFLOW;
                }
            }
            pc += 2;
            break;
        case GPU_TLA_IR_NOT_MEMBER:
            if (!gpuTlaPop(stack, &sp, &b) || !gpuTlaPop(stack, &sp, &a)) return GPU_TLA_IR_STATUS_STACK_UNDERFLOW;
            if (a.kind != 0 || b.kind != 0) return GPU_TLA_IR_STATUS_TYPE_ERROR;
            if (!gpuTlaPush(stack, &sp, gpuTlaBoolSlot(!gpuTlaMember(a.ref, b.ref)))) return GPU_TLA_IR_STATUS_STACK_OVERFLOW;
            pc += 2;
            break;
        case GPU_TLA_IR_FCN_APPLY: {
            if (!gpuTlaPop(stack, &sp, &b) || !gpuTlaPop(stack, &sp, &a)) return GPU_TLA_IR_STATUS_STACK_UNDERFLOW;
            if (a.kind != 0 || b.kind != 0) return GPU_TLA_IR_STATUS_TYPE_ERROR;
            GpuTlaValueRef result;
            if (!gpuTlaFcnApply(a.ref, b.ref, &result)) { printf("generic IR apply failed: pc=%d fcnOffset=%d fcnTag=%d argOffset=%d argTag=%d\n", pc, a.ref.offset, gpuTlaTag(gpuTlaHeader(a.ref)), b.ref.offset, gpuTlaTag(gpuTlaHeader(b.ref))); return GPU_TLA_IR_STATUS_APPLY_FAILED; }
            if (!gpuTlaPush(stack, &sp, gpuTlaRefSlot(result.heap, result.offset))) return GPU_TLA_IR_STATUS_STACK_OVERFLOW;
            pc += 2;
            break;
        }
        case GPU_TLA_IR_AND:
            if (!gpuTlaPop(stack, &sp, &b) || !gpuTlaPop(stack, &sp, &a)) return GPU_TLA_IR_STATUS_STACK_UNDERFLOW;
            if (!gpuTlaSlotToBool(a, &ab) || !gpuTlaSlotToBool(b, &bb)) return GPU_TLA_IR_STATUS_TYPE_ERROR;
            if (!gpuTlaPush(stack, &sp, gpuTlaBoolSlot(ab && bb))) return GPU_TLA_IR_STATUS_STACK_OVERFLOW;
            pc += 2;
            break;
        case GPU_TLA_IR_OR:
            if (!gpuTlaPop(stack, &sp, &b) || !gpuTlaPop(stack, &sp, &a)) return GPU_TLA_IR_STATUS_STACK_UNDERFLOW;
            if (!gpuTlaSlotToBool(a, &ab) || !gpuTlaSlotToBool(b, &bb)) return GPU_TLA_IR_STATUS_TYPE_ERROR;
            if (!gpuTlaPush(stack, &sp, gpuTlaBoolSlot(ab || bb))) return GPU_TLA_IR_STATUS_STACK_OVERFLOW;
            pc += 2;
            break;
        case GPU_TLA_IR_IMPLIES:
            if (!gpuTlaPop(stack, &sp, &b) || !gpuTlaPop(stack, &sp, &a)) return GPU_TLA_IR_STATUS_STACK_UNDERFLOW;
            if (!gpuTlaSlotToBool(a, &ab) || !gpuTlaSlotToBool(b, &bb)) return GPU_TLA_IR_STATUS_TYPE_ERROR;
            if (!gpuTlaPush(stack, &sp, gpuTlaBoolSlot((!ab) || bb))) return GPU_TLA_IR_STATUS_STACK_OVERFLOW;
            pc += 2;
            break;
        case GPU_TLA_IR_EQUIV:
            if (!gpuTlaPop(stack, &sp, &b) || !gpuTlaPop(stack, &sp, &a)) return GPU_TLA_IR_STATUS_STACK_UNDERFLOW;
            if (!gpuTlaSlotToBool(a, &ab) || !gpuTlaSlotToBool(b, &bb)) return GPU_TLA_IR_STATUS_TYPE_ERROR;
            if (!gpuTlaPush(stack, &sp, gpuTlaBoolSlot(ab == bb))) return GPU_TLA_IR_STATUS_STACK_OVERFLOW;
            pc += 2;
            break;
        case GPU_TLA_IR_SUBSETEQ:
            if (!gpuTlaPop(stack, &sp, &b) || !gpuTlaPop(stack, &sp, &a)) return GPU_TLA_IR_STATUS_STACK_UNDERFLOW;
            if (a.kind != 0 || b.kind != 0) return GPU_TLA_IR_STATUS_TYPE_ERROR;
            if (gpuTlaTag(gpuTlaHeader(a.ref)) != GPU_TLA_TAG_SET_ENUM) return GPU_TLA_IR_STATUS_TYPE_ERROR;
            {
                const int arity = gpuTlaArity(gpuTlaHeader(a.ref));
                bool subset = true;
                for (int i = 0; i < arity; i++) {
                    if (!gpuTlaMember(gpuTlaChild(a.ref, i), b.ref)) {
                        subset = false;
                        break;
                    }
                }
                if (!gpuTlaPush(stack, &sp, gpuTlaBoolSlot(subset))) return GPU_TLA_IR_STATUS_STACK_OVERFLOW;
            }
            pc += 2;
            break;
        case GPU_TLA_IR_NOT:
            if (!gpuTlaPop(stack, &sp, &a)) return GPU_TLA_IR_STATUS_STACK_UNDERFLOW;
            if (!gpuTlaSlotToBool(a, &ab)) return GPU_TLA_IR_STATUS_TYPE_ERROR;
            if (!gpuTlaPush(stack, &sp, gpuTlaBoolSlot(!ab))) return GPU_TLA_IR_STATUS_STACK_OVERFLOW;
            pc += 2;
            break;
        case GPU_TLA_IR_ADD:
            if (!gpuTlaPop(stack, &sp, &b) || !gpuTlaPop(stack, &sp, &a)) return GPU_TLA_IR_STATUS_STACK_UNDERFLOW;
            {
                int ai;
                int bi;
                if (!gpuTlaSlotToInt(a, &ai) || !gpuTlaSlotToInt(b, &bi)) return GPU_TLA_IR_STATUS_TYPE_ERROR;
                const int resultStatus = gpuTlaPushIntResult(stack, &sp, (long long) ai + (long long) bi,
                        heap, heapTop, heapWords);
                if (resultStatus != GPU_TLA_IR_STATUS_OK) return resultStatus;
            }
            pc += 2;
            break;
        case GPU_TLA_IR_SUB:
            if (!gpuTlaPop(stack, &sp, &b) || !gpuTlaPop(stack, &sp, &a)) return GPU_TLA_IR_STATUS_STACK_UNDERFLOW;
            {
                int ai;
                int bi;
                if (!gpuTlaSlotToInt(a, &ai) || !gpuTlaSlotToInt(b, &bi)) return GPU_TLA_IR_STATUS_TYPE_ERROR;
                const int resultStatus = gpuTlaPushIntResult(stack, &sp, (long long) ai - (long long) bi,
                        heap, heapTop, heapWords);
                if (resultStatus != GPU_TLA_IR_STATUS_OK) return resultStatus;
            }
            pc += 2;
            break;
        case GPU_TLA_IR_MUL:
            if (!gpuTlaPop(stack, &sp, &b) || !gpuTlaPop(stack, &sp, &a)) return GPU_TLA_IR_STATUS_STACK_UNDERFLOW;
            {
                int ai;
                int bi;
                if (!gpuTlaSlotToInt(a, &ai) || !gpuTlaSlotToInt(b, &bi)) return GPU_TLA_IR_STATUS_TYPE_ERROR;
                const int resultStatus = gpuTlaPushIntResult(stack, &sp, (long long) ai * (long long) bi,
                        heap, heapTop, heapWords);
                if (resultStatus != GPU_TLA_IR_STATUS_OK) return resultStatus;
            }
            pc += 2;
            break;
        case GPU_TLA_IR_DIV:
            if (!gpuTlaPop(stack, &sp, &b) || !gpuTlaPop(stack, &sp, &a)) return GPU_TLA_IR_STATUS_STACK_UNDERFLOW;
            {
                int ai;
                int bi;
                if (!gpuTlaSlotToInt(a, &ai) || !gpuTlaSlotToInt(b, &bi)) return GPU_TLA_IR_STATUS_TYPE_ERROR;
                if (bi == 0 || (ai == -2147483647 - 1 && bi == -1)) {
                    return GPU_TLA_IR_STATUS_ARITHMETIC_ERROR;
                }
                // TLC uses floor division.  C/C++ integer division truncates
                // toward zero, so adjust a non-exact quotient with opposite
                // signs by one.
                long long quotient = (long long) ai / (long long) bi;
                const long long remainder = (long long) ai % (long long) bi;
                if (remainder != 0 && ((ai < 0) != (bi < 0))) quotient--;
                const int resultStatus = gpuTlaPushIntResult(stack, &sp, quotient, heap, heapTop, heapWords);
                if (resultStatus != GPU_TLA_IR_STATUS_OK) return resultStatus;
            }
            pc += 2;
            break;
        case GPU_TLA_IR_MOD:
            if (!gpuTlaPop(stack, &sp, &b) || !gpuTlaPop(stack, &sp, &a)) return GPU_TLA_IR_STATUS_STACK_UNDERFLOW;
            {
                int ai;
                int bi;
                if (!gpuTlaSlotToInt(a, &ai) || !gpuTlaSlotToInt(b, &bi)) return GPU_TLA_IR_STATUS_TYPE_ERROR;
                if (bi <= 0) return GPU_TLA_IR_STATUS_ARITHMETIC_ERROR;
                long long remainder = (long long) ai % (long long) bi;
                if (remainder < 0) remainder += (long long) bi;
                const int resultStatus = gpuTlaPushIntResult(stack, &sp, remainder, heap, heapTop, heapWords);
                if (resultStatus != GPU_TLA_IR_STATUS_OK) return resultStatus;
            }
            pc += 2;
            break;
        case GPU_TLA_IR_NEG:
            if (!gpuTlaPop(stack, &sp, &a)) return GPU_TLA_IR_STATUS_STACK_UNDERFLOW;
            {
                int ai;
                if (!gpuTlaSlotToInt(a, &ai)) return GPU_TLA_IR_STATUS_TYPE_ERROR;
                const int resultStatus = gpuTlaPushIntResult(stack, &sp, -((long long) ai), heap, heapTop, heapWords);
                if (resultStatus != GPU_TLA_IR_STATUS_OK) return resultStatus;
            }
            pc += 2;
            break;
        case GPU_TLA_IR_LT:
        case GPU_TLA_IR_LE:
        case GPU_TLA_IR_GT:
        case GPU_TLA_IR_GE:
            if (!gpuTlaPop(stack, &sp, &b) || !gpuTlaPop(stack, &sp, &a)) return GPU_TLA_IR_STATUS_STACK_UNDERFLOW;
            {
                int ai;
                int bi;
                if (!gpuTlaSlotToInt(a, &ai) || !gpuTlaSlotToInt(b, &bi)) return GPU_TLA_IR_STATUS_TYPE_ERROR;
                bool cmp = false;
                if (op == GPU_TLA_IR_LT) cmp = ai < bi;
                else if (op == GPU_TLA_IR_LE) cmp = ai <= bi;
                else if (op == GPU_TLA_IR_GT) cmp = ai > bi;
                else cmp = ai >= bi;
                if (!gpuTlaPush(stack, &sp, gpuTlaBoolSlot(cmp))) return GPU_TLA_IR_STATUS_STACK_OVERFLOW;
            }
            pc += 2;
            break;
        case GPU_TLA_IR_INTERVAL:
            if (!gpuTlaPop(stack, &sp, &b) || !gpuTlaPop(stack, &sp, &a)) return GPU_TLA_IR_STATUS_STACK_UNDERFLOW;
            {
                int low;
                int high;
                if (!gpuTlaSlotToInt(a, &low) || !gpuTlaSlotToInt(b, &high)) return GPU_TLA_IR_STATUS_TYPE_ERROR;
                GpuTlaValueRef ref;
                if (!gpuTlaAllocInterval(heap, heapTop, heapWords, low, high, &ref)) return GPU_TLA_IR_STATUS_HEAP_OVERFLOW;
                if (!gpuTlaPush(stack, &sp, gpuTlaRefSlot(ref.heap, ref.offset))) return GPU_TLA_IR_STATUS_STACK_OVERFLOW;
            }
            pc += 2;
            break;
        case GPU_TLA_IR_DOMAIN:
            if (!gpuTlaPop(stack, &sp, &a)) return GPU_TLA_IR_STATUS_STACK_UNDERFLOW;
            if (a.kind != 0) return GPU_TLA_IR_STATUS_TYPE_ERROR;
            {
                GpuTlaValueRef ref;
                int capacityError = 0;
                if (!gpuTlaDomain(heap, heapTop, heapWords, a.ref, &ref, &capacityError)) {
                    if (capacityError) return GPU_TLA_IR_STATUS_CAPACITY_EXCEEDED;
                    return GPU_TLA_IR_STATUS_TYPE_ERROR;
                }
                if (!gpuTlaPush(stack, &sp, gpuTlaRefSlot(ref.heap, ref.offset))) return GPU_TLA_IR_STATUS_STACK_OVERFLOW;
            }
            pc += 2;
            break;
        case GPU_TLA_IR_UNION:
            if (!gpuTlaPop(stack, &sp, &a)) return GPU_TLA_IR_STATUS_STACK_UNDERFLOW;
            if (a.kind != 0) return GPU_TLA_IR_STATUS_TYPE_ERROR;
            {
                GpuTlaValueRef ref;
                int capacityError = 0;
                if (!gpuTlaUnion(heap, heapTop, heapWords, a.ref, &ref, &capacityError)) {
                    if (capacityError) return GPU_TLA_IR_STATUS_CAPACITY_EXCEEDED;
                    return GPU_TLA_IR_STATUS_TYPE_ERROR;
                }
                if (!gpuTlaPush(stack, &sp, gpuTlaRefSlot(ref.heap, ref.offset))) return GPU_TLA_IR_STATUS_STACK_OVERFLOW;
            }
            pc += 2;
            break;
        case GPU_TLA_IR_SUBSET:
            if (!gpuTlaPop(stack, &sp, &a)) return GPU_TLA_IR_STATUS_STACK_UNDERFLOW;
            if (a.kind != 0) return GPU_TLA_IR_STATUS_TYPE_ERROR;
            {
                GpuTlaValueRef ref;
                int capacityError = 0;
                if (!gpuTlaSubset(heap, heapTop, heapWords, a.ref, &ref, &capacityError)) {
                    if (capacityError) return GPU_TLA_IR_STATUS_CAPACITY_EXCEEDED;
                    return GPU_TLA_IR_STATUS_TYPE_ERROR;
                }
                if (!gpuTlaPush(stack, &sp, gpuTlaRefSlot(ref.heap, ref.offset))) return GPU_TLA_IR_STATUS_STACK_OVERFLOW;
            }
            pc += 2;
            break;
        case GPU_TLA_IR_SET_UNION:
        case GPU_TLA_IR_SET_INTERSECT:
        case GPU_TLA_IR_SET_DIFF:
            if (!gpuTlaPop(stack, &sp, &b) || !gpuTlaPop(stack, &sp, &a)) return GPU_TLA_IR_STATUS_STACK_UNDERFLOW;
            if (a.kind != 0 || b.kind != 0) return GPU_TLA_IR_STATUS_TYPE_ERROR;
            {
                GpuTlaValueRef ref;
                bool ok = false;
                int capacityError = 0;
                if (op == GPU_TLA_IR_SET_UNION) {
                    ok = gpuTlaSetUnion(heap, heapTop, heapWords, a.ref, b.ref, &ref, &capacityError);
                } else if (op == GPU_TLA_IR_SET_INTERSECT) {
                    ok = gpuTlaSetIntersect(heap, heapTop, heapWords, a.ref, b.ref, &ref, &capacityError);
                } else {
                    ok = gpuTlaSetDiff(heap, heapTop, heapWords, a.ref, b.ref, &ref, &capacityError);
                }
                if (!ok) {
                    if (capacityError) return GPU_TLA_IR_STATUS_CAPACITY_EXCEEDED;
                    return GPU_TLA_IR_STATUS_TYPE_ERROR;
                }
                if (!gpuTlaPush(stack, &sp, gpuTlaRefSlot(ref.heap, ref.offset))) return GPU_TLA_IR_STATUS_STACK_OVERFLOW;
            }
            pc += 2;
            break;
        case GPU_TLA_IR_SET_ENUM:
            if (operand < 0) return GPU_TLA_IR_STATUS_TYPE_ERROR;
            if (operand > 512) return GPU_TLA_IR_STATUS_CAPACITY_EXCEEDED;
            {
                int elems[512];
                for (int i = (int) operand - 1; i >= 0; i--) {
                    if (!gpuTlaPop(stack, &sp, &a)) return GPU_TLA_IR_STATUS_STACK_UNDERFLOW;
                    if (a.kind != 0) {
                        if (dSemanticIdentityMode != GPU_IDENTITY_NEW_LEGACY64) return GPU_TLA_IR_STATUS_TYPE_ERROR;
                        const int status = gpuTlaMaterializeSlot(&a, heap, heapTop, heapWords);
                        if (status != GPU_TLA_IR_STATUS_OK) return status;
                    }
                    elems[i] = a.ref.offset;
                }
                GpuTlaValueRef ref;
                if (!gpuTlaAllocSetEnum(heap, heapTop, heapWords, elems, (int) operand, &ref,
                        GpuTlaSetConstruction::Literal)) {
                    return GPU_TLA_IR_STATUS_HEAP_OVERFLOW;
                }
                if (!gpuTlaPush(stack, &sp, gpuTlaRefSlot(ref.heap, ref.offset))) return GPU_TLA_IR_STATUS_STACK_OVERFLOW;
            }
            pc += 2;
            break;
        case GPU_TLA_IR_TUPLE:
            if (operand < 0) return GPU_TLA_IR_STATUS_TYPE_ERROR;
            if (operand > 512) return GPU_TLA_IR_STATUS_CAPACITY_EXCEEDED;
            {
                int elems[512];
                for (int i = (int) operand - 1; i >= 0; i--) {
                    if (!gpuTlaPop(stack, &sp, &a)) return GPU_TLA_IR_STATUS_STACK_UNDERFLOW;
                    const int valueStatus = gpuTlaMaterializeSlot(&a, heap, heapTop, heapWords);
                    if (valueStatus != GPU_TLA_IR_STATUS_OK) return valueStatus;
                    elems[i] = a.ref.offset;
                }
                int off = -1;
                if (!gpuTlaAllocWords(heap, heapTop, heapWords, 1 + (int) operand, &off)) return GPU_TLA_IR_STATUS_HEAP_OVERFLOW;
                heap[off] = gpuTlaMakeHeader(GPU_TLA_TAG_TUPLE, (int) operand, 0U);
                for (int i = 0; i < (int) operand; i++) heap[off + 1 + i] = elems[i];
                if (!gpuTlaPush(stack, &sp, gpuTlaRefSlot(heap, off))) return GPU_TLA_IR_STATUS_STACK_OVERFLOW;
            }
            pc += 2;
            break;
        case GPU_TLA_IR_CARTESIAN: {
            if (operand <= 0 || operand > sp) return GPU_TLA_IR_STATUS_TYPE_ERROR;
            if (operand > 32) return GPU_TLA_IR_STATUS_CAPACITY_EXCEEDED;
            GpuTlaValueRef domains[32];
            int sizes[32];
            long long total = 1LL;
            for (int i = (int) operand - 1; i >= 0; i--) {
                if (!gpuTlaPop(stack, &sp, &a) || a.kind != 0) return GPU_TLA_IR_STATUS_STACK_UNDERFLOW;
                domains[i] = a.ref;
                if (!gpuTlaPrepareSetDomain(heap, heapTop, heapWords, &domains[i])) {
                    return GPU_TLA_IR_STATUS_HEAP_OVERFLOW;
                }
                if (!gpuTlaEnumSize(domains[i], &sizes[i])) return GPU_TLA_IR_STATUS_TYPE_ERROR;
                if (sizes[i] == 0) total = 0LL;
                if (total != 0LL) {
                    total *= (long long) sizes[i];
                    if (total > 1048576LL) return GPU_TLA_IR_STATUS_CAPACITY_EXCEEDED;
                }
            }
            int setOffset = -1;
            if (!gpuTlaAllocWords(heap, heapTop, heapWords, 1 + (int) total, &setOffset)) {
                return GPU_TLA_IR_STATUS_HEAP_OVERFLOW;
            }
            // Cartesian tuples differ in at least one position because
            // each input domain was prepared before enumeration.
            heap[setOffset] = gpuTlaMakeHeader(GPU_TLA_TAG_SET_ENUM, (int) total, gpuTlaProvenUniqueSetAux());
            for (int combo = 0; combo < (int) total; combo++) {
                int elems[32];
                int q = combo;
                for (int i = (int) operand - 1; i >= 0; i--) {
                    const int choice = q % sizes[i];
                    q /= sizes[i];
                    if (!gpuTlaEnumChoiceOffset(heap, heapTop, heapWords, domains[i], choice, &elems[i])) {
                        return GPU_TLA_IR_STATUS_HEAP_OVERFLOW;
                    }
                }
                GpuTlaValueRef tuple;
                if (!gpuTlaAllocTuple(heap, heapTop, heapWords, elems, (int) operand, &tuple)) {
                    return GPU_TLA_IR_STATUS_HEAP_OVERFLOW;
                }
                heap[setOffset + 1 + combo] = (long long) tuple.offset;
            }
            if (!gpuTlaPush(stack, &sp, gpuTlaRefSlot(heap, setOffset))) {
                return GPU_TLA_IR_STATUS_STACK_OVERFLOW;
            }
            pc += 2;
            break;
        }
        case GPU_TLA_IR_RECORD_ONE:
            if (!gpuTlaPop(stack, &sp, &a)) return GPU_TLA_IR_STATUS_STACK_UNDERFLOW;
            if (a.kind != 0) return GPU_TLA_IR_STATUS_TYPE_ERROR;
            {
                long long fields[1];
                int values[1];
                fields[0] = operand;
                values[0] = a.ref.offset;
                GpuTlaValueRef ref;
                if (!gpuTlaAllocRecord(heap, heapTop, heapWords, fields, values, 1, &ref)) return GPU_TLA_IR_STATUS_HEAP_OVERFLOW;
                if (!gpuTlaPush(stack, &sp, gpuTlaRefSlot(ref.heap, ref.offset))) return GPU_TLA_IR_STATUS_STACK_OVERFLOW;
            }
            pc += 2;
            break;
        case GPU_TLA_IR_RECORD_APPEND:
            if (!gpuTlaPop(stack, &sp, &b) || !gpuTlaPop(stack, &sp, &a)) return GPU_TLA_IR_STATUS_STACK_UNDERFLOW;
            if (a.kind != 0 || b.kind != 0) return GPU_TLA_IR_STATUS_TYPE_ERROR;
            {
                GpuTlaValueRef ref;
                int capacityError = 0;
                if (!gpuTlaRecordAppend(heap, heapTop, heapWords, a.ref,
                        operand, b.ref, &ref, &capacityError)) {
                    if (capacityError) return GPU_TLA_IR_STATUS_CAPACITY_EXCEEDED;
                    return GPU_TLA_IR_STATUS_TYPE_ERROR;
                }
                if (!gpuTlaPush(stack, &sp, gpuTlaRefSlot(ref.heap, ref.offset))) return GPU_TLA_IR_STATUS_STACK_OVERFLOW;
            }
            pc += 2;
            break;
        case GPU_TLA_IR_RECORD_SELECT:
            if (!gpuTlaPop(stack, &sp, &a)) return GPU_TLA_IR_STATUS_STACK_UNDERFLOW;
            if (a.kind != 0) return GPU_TLA_IR_STATUS_TYPE_ERROR;
            {
                GpuTlaValueRef ref;
                if (!gpuTlaRecordSelectByField(a.ref, operand, &ref)) { printf("generic IR record select failed: pc=%d offset=%d tag=%d arity=%d field=%lld first=%lld second=%lld\n", pc, a.ref.offset, gpuTlaTag(gpuTlaHeader(a.ref)), gpuTlaArity(gpuTlaHeader(a.ref)), operand, gpuTlaArity(gpuTlaHeader(a.ref)) > 0 ? gpuTlaPayload(a.ref, 0) : 0LL, gpuTlaArity(gpuTlaHeader(a.ref)) > 1 ? gpuTlaPayload(a.ref, 1) : 0LL); return GPU_TLA_IR_STATUS_APPLY_FAILED; }
                if (!gpuTlaPush(stack, &sp, gpuTlaRefSlot(ref.heap, ref.offset))) return GPU_TLA_IR_STATUS_STACK_OVERFLOW;
            }
            pc += 2;
            break;
        case GPU_TLA_IR_RECORD_SET_ONE:
            if (!gpuTlaPop(stack, &sp, &a)) return GPU_TLA_IR_STATUS_STACK_UNDERFLOW;
            if (a.kind != 0) return GPU_TLA_IR_STATUS_TYPE_ERROR;
            {
                GpuTlaValueRef ref;
                int capacityError = 0;
                if (!gpuTlaAllocRecordSetOne(heap, heapTop, heapWords,
                        operand, a.ref, &ref, &capacityError)) {
                    if (capacityError) return GPU_TLA_IR_STATUS_CAPACITY_EXCEEDED;
                    if (gpuTlaHeapExhausted(heapTop, heapWords)) return GPU_TLA_IR_STATUS_HEAP_OVERFLOW;
                    return GPU_TLA_IR_STATUS_TYPE_ERROR;
                }
                if (!gpuTlaPush(stack, &sp, gpuTlaRefSlot(ref.heap, ref.offset))) return GPU_TLA_IR_STATUS_STACK_OVERFLOW;
            }
            pc += 2;
            break;
        case GPU_TLA_IR_RECORD_SET_APPEND:
            if (!gpuTlaPop(stack, &sp, &b) || !gpuTlaPop(stack, &sp, &a)) return GPU_TLA_IR_STATUS_STACK_UNDERFLOW;
            if (a.kind != 0 || b.kind != 0) return GPU_TLA_IR_STATUS_TYPE_ERROR;
            {
                GpuTlaValueRef ref;
                int capacityError = 0;
                if (!gpuTlaAllocRecordSetAppend(heap, heapTop, heapWords,
                        a.ref, operand, b.ref, &ref, &capacityError)) {
                    if (capacityError) return GPU_TLA_IR_STATUS_CAPACITY_EXCEEDED;
                    if (gpuTlaHeapExhausted(heapTop, heapWords)) return GPU_TLA_IR_STATUS_HEAP_OVERFLOW;
                    return GPU_TLA_IR_STATUS_TYPE_ERROR;
                }
                if (!gpuTlaPush(stack, &sp, gpuTlaRefSlot(ref.heap, ref.offset))) return GPU_TLA_IR_STATUS_STACK_OVERFLOW;
            }
            pc += 2;
            break;
        case GPU_TLA_IR_SET_OF_FCNS:
            if (!gpuTlaPop(stack, &sp, &b) || !gpuTlaPop(stack, &sp, &a)) return GPU_TLA_IR_STATUS_STACK_UNDERFLOW;
            if (a.kind != 0 || b.kind != 0) return GPU_TLA_IR_STATUS_TYPE_ERROR;
            {
                GpuTlaValueRef ref;
                int capacityError = 0;
                if (!gpuTlaAllocSetOfFcns(heap, heapTop, heapWords,
                        a.ref, b.ref, &ref, &capacityError)) {
                    if (capacityError) return GPU_TLA_IR_STATUS_CAPACITY_EXCEEDED;
                    if (gpuTlaHeapExhausted(heapTop, heapWords)) return GPU_TLA_IR_STATUS_HEAP_OVERFLOW;
                    return GPU_TLA_IR_STATUS_TYPE_ERROR;
                }
                if (!gpuTlaPush(stack, &sp, gpuTlaRefSlot(ref.heap, ref.offset))) return GPU_TLA_IR_STATUS_STACK_OVERFLOW;
            }
            pc += 2;
            break;
        case GPU_TLA_IR_FCN_FROM_PAIRS:
            if (!gpuTlaPop(stack, &sp, &a)) return GPU_TLA_IR_STATUS_STACK_UNDERFLOW;
            if (a.kind != 0) return GPU_TLA_IR_STATUS_TYPE_ERROR;
            {
                GpuTlaValueRef ref;
                int capacityError = 0;
                if (!gpuTlaFcnFromPairs(heap, heapTop, heapWords, a.ref, &ref, &capacityError)) {
                    if (capacityError) return GPU_TLA_IR_STATUS_CAPACITY_EXCEEDED;
                    if (gpuTlaHeapExhausted(heapTop, heapWords)) {
                        return GPU_TLA_IR_STATUS_HEAP_OVERFLOW;
                    }
                    return GPU_TLA_IR_STATUS_TYPE_ERROR;
                }
                if (!gpuTlaPush(stack, &sp, gpuTlaRefSlot(ref.heap, ref.offset))) {
                    return GPU_TLA_IR_STATUS_STACK_OVERFLOW;
                }
            }
            pc += 2;
            break;
        case GPU_TLA_IR_CARDINALITY:
            if (!gpuTlaPop(stack, &sp, &a)) return GPU_TLA_IR_STATUS_STACK_UNDERFLOW;
            if (a.kind != 0) return GPU_TLA_IR_STATUS_TYPE_ERROR;
            {
                int cardinality = 0;
                if (!gpuTlaSetCardinality(a.ref, &cardinality)) return GPU_TLA_IR_STATUS_TYPE_ERROR;
                const int resultStatus = gpuTlaPushIntResult(stack, &sp, cardinality,
                        heap, heapTop, heapWords);
                if (resultStatus != GPU_TLA_IR_STATUS_OK) return resultStatus;
            }
            pc += 2;
            break;
        case GPU_TLA_IR_SET_TO_SEQ:
            if (!dSemanticEnabled) return GPU_TLA_IR_STATUS_BAD_OPCODE;
            if (!gpuTlaPop(stack, &sp, &a) || a.kind != 0) {
                return GPU_TLA_IR_STATUS_STACK_UNDERFLOW;
            }
            {
                const GpuSemanticRef set = semanticHeapRef(
                        a.ref.heap, a.ref.offset, 0);
                int size = 0;
                if (!semanticSetCardinality(set, 0, &size)) {
                    return GPU_TLA_IR_STATUS_TYPE_ERROR;
                }
                if (size < 0 || size > 512) {
                    return GPU_TLA_IR_STATUS_CAPACITY_EXCEEDED;
                }
                int elements[512];
                bool havePrevious = false;
                GpuSemanticRef previous = semanticIntRef(0);
                for (int i = 0; i < size; i++) {
                    GpuSemanticRef next;
                    if (!semanticSetNext(set, havePrevious, previous, 0, &next)) {
                        return GPU_TLA_IR_STATUS_TYPE_ERROR;
                    }
                    if (next.virtualTag == GPU_TLA_TAG_INT) {
                        GpuTlaValueRef materialized;
                        if (!gpuTlaAllocInt(heap, heapTop, heapWords,
                                next.virtualInt, &materialized)) {
                            return GPU_TLA_IR_STATUS_HEAP_OVERFLOW;
                        }
                        elements[i] = materialized.offset;
                    } else if (next.virtualTag < 0) {
                        elements[i] = next.offset;
                    } else {
                        return GPU_TLA_IR_STATUS_TYPE_ERROR;
                    }
                    previous = next;
                    havePrevious = true;
                }
                GpuTlaValueRef sequence;
                if (!gpuTlaAllocTuple(heap, heapTop, heapWords,
                        elements, size, &sequence)) {
                    return GPU_TLA_IR_STATUS_HEAP_OVERFLOW;
                }
                if (!gpuTlaPush(stack, &sp,
                        gpuTlaRefSlot(sequence.heap, sequence.offset))) {
                    return GPU_TLA_IR_STATUS_STACK_OVERFLOW;
                }
            }
            pc += 2;
            break;
        case GPU_TLA_IR_LEN:
            if (!gpuTlaPop(stack, &sp, &a)) return GPU_TLA_IR_STATUS_STACK_UNDERFLOW;
            if (a.kind != 0) return GPU_TLA_IR_STATUS_TYPE_ERROR;
            {
                int length = 0;
                if (!gpuTlaSequenceLength(a.ref, &length)) return GPU_TLA_IR_STATUS_TYPE_ERROR;
                const int resultStatus = gpuTlaPushIntResult(stack, &sp, length,
                        heap, heapTop, heapWords);
                if (resultStatus != GPU_TLA_IR_STATUS_OK) return resultStatus;
            }
            pc += 2;
            break;
        case GPU_TLA_IR_CONCAT:
            if (!gpuTlaPop(stack, &sp, &b) || !gpuTlaPop(stack, &sp, &a)) {
                return GPU_TLA_IR_STATUS_STACK_UNDERFLOW;
            }
            if (a.kind != 0 || b.kind != 0) return GPU_TLA_IR_STATUS_TYPE_ERROR;
            {
                GpuTlaValueRef sequence;
                if (!gpuTlaConcatSequences(heap, heapTop, heapWords,
                        a.ref, b.ref, &sequence)) {
                    if (gpuTlaHeapExhausted(heapTop, heapWords)) {
                        return GPU_TLA_IR_STATUS_HEAP_OVERFLOW;
                    }
                    return GPU_TLA_IR_STATUS_TYPE_ERROR;
                }
                if (!gpuTlaPush(stack, &sp, gpuTlaRefSlot(sequence.heap, sequence.offset))) {
                    return GPU_TLA_IR_STATUS_STACK_OVERFLOW;
                }
            }
            pc += 2;
            break;
        case GPU_TLA_IR_EXCEPT_UPDATE:
            if (operand <= 0) return GPU_TLA_IR_STATUS_TYPE_ERROR;
            if (operand > 32) return GPU_TLA_IR_STATUS_CAPACITY_EXCEEDED;
            if (!gpuTlaPop(stack, &sp, &b)) return GPU_TLA_IR_STATUS_STACK_UNDERFLOW;
            if (b.kind != 0) return GPU_TLA_IR_STATUS_TYPE_ERROR;
            {
                int path[32];
                for (int i = (int) operand - 1; i >= 0; i--) {
                    if (!gpuTlaPop(stack, &sp, &a)) return GPU_TLA_IR_STATUS_STACK_UNDERFLOW;
                    if (a.kind != 0) return GPU_TLA_IR_STATUS_TYPE_ERROR;
                    path[i] = a.ref.offset;
                }
                if (!gpuTlaPop(stack, &sp, &a)) return GPU_TLA_IR_STATUS_STACK_UNDERFLOW;
                if (a.kind != 0) return GPU_TLA_IR_STATUS_TYPE_ERROR;
                GpuTlaValueRef ref;
                int capacityError = 0;
                if (!gpuTlaExceptUpdate(heap, heapTop, heapWords, a.ref, path,
                        (int) operand, b.ref, &ref, &capacityError)) {
                    if (capacityError) return GPU_TLA_IR_STATUS_CAPACITY_EXCEEDED;
                    // EXCEPT can fail either because its path is invalid or because
                    // a persistent copy-on-write update exhausted the value heap.
                    if (gpuTlaHeapExhausted(heapTop, heapWords)) return GPU_TLA_IR_STATUS_HEAP_OVERFLOW;
                    return GPU_TLA_IR_STATUS_TYPE_ERROR;
                }
                if (!gpuTlaPush(stack, &sp, gpuTlaRefSlot(ref.heap, ref.offset))) return GPU_TLA_IR_STATUS_STACK_OVERFLOW;
            }
            pc += 2;
            break;
        case GPU_TLA_IR_EXISTS_BEGIN:
        case GPU_TLA_IR_FORALL_BEGIN:
        case GPU_TLA_IR_FILTER_BEGIN:
        case GPU_TLA_IR_MAP_BEGIN:
        case GPU_TLA_IR_CHOOSE_BEGIN:
        case GPU_TLA_IR_FCN_BEGIN:
        case GPU_TLA_IR_SELECT_SEQ_BEGIN: {
            if (loopSp >= 64 || localRoots == NULL || localCount <= 0) return GPU_TLA_IR_STATUS_STACK_OVERFLOW;
            if (!gpuTlaPop(stack, &sp, &a) || a.kind != 0) return GPU_TLA_IR_STATUS_STACK_UNDERFLOW;
            const int slot = (int) (((unsigned long long) operand) >> 32);
            const int endPc = (int) (unsigned int) operand;
            if (slot < 0 || slot >= localCount || endPc < 0 || endPc >= programLen) return GPU_TLA_IR_STATUS_BAD_OPCODE;
            GpuTlaValueRef domain = a.ref;
            if (op == GPU_TLA_IR_FCN_BEGIN && heapWords < 0 && endPc >= pc + 4) {
                const unsigned id = (unsigned long long)program[endPc - 1] >> 32;
                auto* arena = reinterpret_cast<InvariantArena*>(heapTop);
                if (id && id <= 8 && (arena->memoValid & (1U << (id - 1)))
                        && arena->memoDomains[id - 1] == domain.offset) {
                    if (!gpuTlaPush(stack, &sp, gpuTlaRefSlot(heap, arena->memoResults[id - 1])))
                        return GPU_TLA_IR_STATUS_STACK_OVERFLOW;
                    pc = endPc;
                    break;
                }
            }
#ifdef TLC_INVARIANT_DIAGNOSTICS
            if (op == GPU_TLA_IR_FCN_BEGIN && heapWords < 0) {
                auto* arena = reinterpret_cast<InvariantArena*>(heapTop);
                if (arena->ordinal < diagnosticOrdinals && arena->memoSlot >= 0)
                    atomicAdd(&invariantMemoMetrics[arena->ordinal][arena->memoSlot].constructors, 1ULL);
            }
#endif
            if ((op == GPU_TLA_IR_FCN_BEGIN || op == GPU_TLA_IR_MAP_BEGIN)
                    && !gpuTlaPrepareSetDomain(heap, heapTop, heapWords, &domain)) {
                return GPU_TLA_IR_STATUS_HEAP_OVERFLOW;
            }
            int size = 0;
            if (op == GPU_TLA_IR_SELECT_SEQ_BEGIN) {
                if (!gpuTlaSequenceLength(domain, &size)) return GPU_TLA_IR_STATUS_TYPE_ERROR;
            } else if (!gpuTlaEnumSize(domain, &size)) {
                return GPU_TLA_IR_STATUS_TYPE_ERROR;
            }
            if (size == 0) {
                if (op == GPU_TLA_IR_CHOOSE_BEGIN) return GPU_TLA_IR_STATUS_CHOOSE_FAILED;
                if (op == GPU_TLA_IR_FCN_BEGIN) {
                    long long noDomains[1];
                    int noValues[1];
                    GpuTlaValueRef emptyFcn;
                    if (!gpuTlaAllocFcnRcdExplicit(heap, heapTop, heapWords,
                            noDomains, noValues, 0, &emptyFcn)) return GPU_TLA_IR_STATUS_HEAP_OVERFLOW;
                    if (!gpuTlaPush(stack, &sp, gpuTlaRefSlot(heap, emptyFcn.offset))) {
                        return GPU_TLA_IR_STATUS_STACK_OVERFLOW;
                    }
                } else if (op == GPU_TLA_IR_SELECT_SEQ_BEGIN) {
                    GpuTlaValueRef empty;
                    if (!gpuTlaAllocTuple(heap, heapTop, heapWords, NULL, 0, &empty)) {
                        return GPU_TLA_IR_STATUS_HEAP_OVERFLOW;
                    }
                    if (!gpuTlaPush(stack, &sp, gpuTlaRefSlot(heap, empty.offset))) {
                        return GPU_TLA_IR_STATUS_STACK_OVERFLOW;
                    }
                } else if (op == GPU_TLA_IR_FILTER_BEGIN || op == GPU_TLA_IR_MAP_BEGIN) {
                    GpuTlaValueRef empty;
                    if (!gpuTlaAllocSetEnum(heap, heapTop, heapWords, NULL, 0, &empty)) return GPU_TLA_IR_STATUS_HEAP_OVERFLOW;
                    if (!gpuTlaPush(stack, &sp, gpuTlaRefSlot(heap, empty.offset))) return GPU_TLA_IR_STATUS_STACK_OVERFLOW;
                } else if (!gpuTlaPush(stack, &sp, gpuTlaBoolSlot(op == GPU_TLA_IR_FORALL_BEGIN))) {
                    return GPU_TLA_IR_STATUS_STACK_OVERFLOW;
                }
                pc = endPc;
                break;
            }
            int choiceOffset = -1;
            if (op == GPU_TLA_IR_SELECT_SEQ_BEGIN) {
                if (!gpuTlaSequenceElement(domain, 1, &choiceOffset)) return GPU_TLA_IR_STATUS_TYPE_ERROR;
            } else if (op == GPU_TLA_IR_CHOOSE_BEGIN && dSemanticEnabled) {
                const int status = gpuTlaChooseOffset(heap, heapTop, heapWords, domain, false, -1, &choiceOffset);
                if (status != GPU_TLA_IR_STATUS_OK) return status;
            } else if (!gpuTlaEnumChoiceOffset(heap, heapTop, heapWords, domain, 0, &choiceOffset)) {
                return GPU_TLA_IR_STATUS_HEAP_OVERFLOW;
            }
            GpuTlaLoopFrame& frame = loops[loopSp++];
            frame.kind = op; frame.slot = slot; frame.domainOffset = domain.offset; frame.size = size;
            frame.index = 0; frame.baseSp = sp; frame.bodyPc = pc + 2; frame.endPc = endPc;
            frame.outputOffset = -1; frame.outputCount = 0;
            if (op == GPU_TLA_IR_FILTER_BEGIN || op == GPU_TLA_IR_MAP_BEGIN
                    || op == GPU_TLA_IR_SELECT_SEQ_BEGIN) {
                int outOffset = -1;
                if (!gpuTlaAllocWords(heap, heapTop, heapWords, 1 + size, &outOffset)) return GPU_TLA_IR_STATUS_HEAP_OVERFLOW;
                heap[outOffset] = gpuTlaMakeHeader(
                        op == GPU_TLA_IR_SELECT_SEQ_BEGIN ? GPU_TLA_TAG_TUPLE : GPU_TLA_TAG_SET_ENUM,
                        0, 0U);
                frame.outputOffset = outOffset;
            } else if (op == GPU_TLA_IR_FCN_BEGIN) {
                int outOffset = -1;
                if (!gpuTlaAllocWords(heap, heapTop, heapWords, 1 + 2 * size, &outOffset)) {
                    return GPU_TLA_IR_STATUS_HEAP_OVERFLOW;
                }
                frame.outputOffset = outOffset;
                // Preserve the original offset for the function memo key.
                frame.outputCount = a.ref.offset;
            }
            localRoots[slot] = choiceOffset;
            pc += 2;
            break;
        }
        case GPU_TLA_IR_EXISTS_NEXT:
        case GPU_TLA_IR_FORALL_NEXT:
        case GPU_TLA_IR_FILTER_NEXT:
        case GPU_TLA_IR_MAP_NEXT:
        case GPU_TLA_IR_CHOOSE_NEXT:
        case GPU_TLA_IR_FCN_NEXT:
        case GPU_TLA_IR_SELECT_SEQ_NEXT: {
            if (loopSp <= 0) return GPU_TLA_IR_STATUS_BAD_OPCODE;
            GpuTlaLoopFrame& frame = loops[loopSp - 1];
            const bool matchingLoop =
                    (op == GPU_TLA_IR_EXISTS_NEXT && frame.kind == GPU_TLA_IR_EXISTS_BEGIN)
                    || (op == GPU_TLA_IR_FORALL_NEXT && frame.kind == GPU_TLA_IR_FORALL_BEGIN)
                    || (op == GPU_TLA_IR_FILTER_NEXT && frame.kind == GPU_TLA_IR_FILTER_BEGIN)
                    || (op == GPU_TLA_IR_MAP_NEXT && frame.kind == GPU_TLA_IR_MAP_BEGIN)
                    || (op == GPU_TLA_IR_CHOOSE_NEXT && frame.kind == GPU_TLA_IR_CHOOSE_BEGIN)
                    || (op == GPU_TLA_IR_FCN_NEXT && frame.kind == GPU_TLA_IR_FCN_BEGIN)
                    || (op == GPU_TLA_IR_SELECT_SEQ_NEXT && frame.kind == GPU_TLA_IR_SELECT_SEQ_BEGIN);
            if (!matchingLoop) return GPU_TLA_IR_STATUS_BAD_OPCODE;
            GpuTlaEvalSlot result;
            if (!gpuTlaPop(stack, &sp, &result)) return GPU_TLA_IR_STATUS_STACK_UNDERFLOW;
            bool keep = false;
            if (frame.kind == GPU_TLA_IR_MAP_BEGIN || frame.kind == GPU_TLA_IR_FCN_BEGIN) {
                const int valueStatus = gpuTlaMaterializeSlot(&result, heap, heapTop, heapWords);
                if (valueStatus != GPU_TLA_IR_STATUS_OK) return valueStatus;
                keep = true;
            } else {
                if (!gpuTlaSlotToBool(result, &keep)) return GPU_TLA_IR_STATUS_TYPE_ERROR;
            }
            if (frame.kind == GPU_TLA_IR_CHOOSE_BEGIN && keep) {
                const int chosen = (int) localRoots[frame.slot];
                const int endPc = frame.endPc;
                loopSp--;
                if (!gpuTlaPush(stack, &sp, gpuTlaRefSlot(heap, chosen))) {
                    return GPU_TLA_IR_STATUS_STACK_OVERFLOW;
                }
                pc = endPc;
                break;
            }
            if ((frame.kind == GPU_TLA_IR_EXISTS_BEGIN && keep) || (frame.kind == GPU_TLA_IR_FORALL_BEGIN && !keep)) {
                loopSp--;
                if (!gpuTlaPush(stack, &sp, gpuTlaBoolSlot(keep))) return GPU_TLA_IR_STATUS_STACK_OVERFLOW;
                pc = frame.endPc;
                break;
            }
            if (frame.kind == GPU_TLA_IR_FILTER_BEGIN && keep) {
                bool duplicate = false;
                for (int i = 0; i < frame.outputCount; i++) {
                    GpuTlaValueRef existing; existing.heap = heap; existing.offset = (int) heap[frame.outputOffset + 1 + i];
                    GpuTlaValueRef candidate; candidate.heap = heap; candidate.offset = (int) localRoots[frame.slot];
                    if (gpuTlaEqualsDispatch(existing, candidate)) { duplicate = true; break; }
                }
                if (!duplicate) heap[frame.outputOffset + 1 + frame.outputCount++] = localRoots[frame.slot];
            } else if (frame.kind == GPU_TLA_IR_SELECT_SEQ_BEGIN && keep) {
                heap[frame.outputOffset + 1 + frame.outputCount++] = localRoots[frame.slot];
            } else if (frame.kind == GPU_TLA_IR_MAP_BEGIN && keep) {
                bool duplicate = false;
                for (int i = 0; i < frame.outputCount; i++) {
                    GpuTlaValueRef existing; existing.heap = heap; existing.offset = (int) heap[frame.outputOffset + 1 + i];
                    if (gpuTlaEqualsDispatch(existing, result.ref)) { duplicate = true; break; }
                }
                if (!duplicate) heap[frame.outputOffset + 1 + frame.outputCount++] = result.ref.offset;
            } else if (frame.kind == GPU_TLA_IR_FCN_BEGIN) {
                heap[frame.outputOffset + 1 + frame.index] = localRoots[frame.slot];
                heap[frame.outputOffset + 1 + frame.size + frame.index] = result.ref.offset;
            }
            if (frame.index + 1 >= frame.size) {
                loopSp--;
                if (frame.kind == GPU_TLA_IR_FILTER_BEGIN || frame.kind == GPU_TLA_IR_MAP_BEGIN
                        || frame.kind == GPU_TLA_IR_SELECT_SEQ_BEGIN) {
                    if (frame.kind == GPU_TLA_IR_SELECT_SEQ_BEGIN) {
                        heap[frame.outputOffset] = gpuTlaMakeHeader(GPU_TLA_TAG_TUPLE, frame.outputCount, 0U);
                    } else {
                        gpuTlaFinalizeDerivedSet(heap, frame.outputOffset, frame.outputCount);
                    }
                    if (!gpuTlaPush(stack, &sp, gpuTlaRefSlot(heap, frame.outputOffset))) return GPU_TLA_IR_STATUS_STACK_OVERFLOW;
                } else if (frame.kind == GPU_TLA_IR_FCN_BEGIN) {
                    const unsigned id = (unsigned long long)operand >> 32;
                    if (heapWords < 0 && id && id <= 8) {
                        auto* arena = reinterpret_cast<InvariantArena*>(heapTop);
                        arena->memoDomains[id - 1] = frame.outputCount;
                        arena->memoResults[id - 1] = frame.outputOffset;
                        arena->memoValid |= 1U << (id - 1);
                    }
                    heap[frame.outputOffset] = gpuTlaMakeHeader(
                            GPU_TLA_TAG_FCN_RCD, frame.size, GPU_TLA_FCN_DOMAIN_EXPLICIT);
                    if (!gpuTlaPush(stack, &sp, gpuTlaRefSlot(heap, frame.outputOffset))) {
                        return GPU_TLA_IR_STATUS_STACK_OVERFLOW;
                    }
                } else if (frame.kind == GPU_TLA_IR_CHOOSE_BEGIN) {
                    return GPU_TLA_IR_STATUS_CHOOSE_FAILED;
                } else {
                    const bool finalValue = frame.kind == GPU_TLA_IR_FORALL_BEGIN;
                    if (!gpuTlaPush(stack, &sp, gpuTlaBoolSlot(finalValue))) return GPU_TLA_IR_STATUS_STACK_OVERFLOW;
                }
                pc = frame.endPc;
                break;
            }
            frame.index++;
            int choiceOffset = -1;
            GpuTlaValueRef domain; domain.heap = heap; domain.offset = frame.domainOffset;
            if (frame.kind == GPU_TLA_IR_SELECT_SEQ_BEGIN) {
                if (!gpuTlaSequenceElement(domain, frame.index + 1, &choiceOffset)) {
                    return GPU_TLA_IR_STATUS_TYPE_ERROR;
                }
            } else if (frame.kind == GPU_TLA_IR_CHOOSE_BEGIN && dSemanticEnabled) {
                const int status = gpuTlaChooseOffset(heap, heapTop, heapWords, domain, true,
                        (int) localRoots[frame.slot], &choiceOffset);
                if (status != GPU_TLA_IR_STATUS_OK) return status;
            } else if (!gpuTlaEnumChoiceOffset(heap, heapTop, heapWords, domain, frame.index, &choiceOffset)) {
                return GPU_TLA_IR_STATUS_HEAP_OVERFLOW;
            }
            localRoots[frame.slot] = choiceOffset;
            sp = frame.baseSp;
            pc = (int) operand;
            break;
        }
        case GPU_TLA_IR_EXCEPT_SAVE_AT: {
            const int slot = (int) (((unsigned long long) operand) >> 32);
            const int pathLen = (int) (unsigned int) operand;
            const int baseIndex = sp - pathLen - 1;
            if (slot < 0 || slot >= localCount || pathLen <= 0 || baseIndex < 0 || localRoots == NULL) return GPU_TLA_IR_STATUS_TYPE_ERROR;
            if (stack[baseIndex].kind != 0) return GPU_TLA_IR_STATUS_TYPE_ERROR;
            int path[32];
            if (pathLen > 32) return GPU_TLA_IR_STATUS_CAPACITY_EXCEEDED;
            for (int i = 0; i < pathLen; i++) {
                if (stack[baseIndex + 1 + i].kind != 0) return GPU_TLA_IR_STATUS_TYPE_ERROR;
                path[i] = stack[baseIndex + 1 + i].ref.offset;
            }
            GpuTlaValueRef selected;
            if (!gpuTlaExceptSelect(stack[baseIndex].ref, path, pathLen, &selected)) return GPU_TLA_IR_STATUS_APPLY_FAILED;
            localRoots[slot] = selected.offset;
            pc += 2;
            break;
        }
        case GPU_TLA_IR_JUMP_IF_FALSE:
            if (operand < 0 || operand >= programLen || (operand % 2) != 0) return GPU_TLA_IR_STATUS_BAD_OPCODE;
            if (!gpuTlaPop(stack, &sp, &a)) return GPU_TLA_IR_STATUS_STACK_UNDERFLOW;
            if (!gpuTlaSlotToBool(a, &ab)) return GPU_TLA_IR_STATUS_TYPE_ERROR;
            pc = ab ? pc + 2 : (int) operand;
            break;
        case GPU_TLA_IR_JUMP:
            if (operand < 0 || operand >= programLen || (operand % 2) != 0) return GPU_TLA_IR_STATUS_BAD_OPCODE;
            pc = (int) operand;
            break;
        case GPU_TLA_IR_INVARIANT_MEMO_BEGIN:
        case GPU_TLA_IR_INVARIANT_MEMO_END: {
            const bool begin = op == GPU_TLA_IR_INVARIANT_MEMO_BEGIN;
            const int site = (int)((operand >> 32) & 7);
            if (heapWords >= 0) {
                pc += 2;
                break;
            }
            auto* arena = reinterpret_cast<InvariantArena*>(heapTop);
#ifdef TLC_INVARIANT_DIAGNOSTICS
            auto* metric = arena->ordinal < diagnosticOrdinals
                    ? &invariantMemoMetrics[arena->ordinal][site] : nullptr;
            arena->memoSlot = begin ? site : -1;
            if (begin && metric) atomicAdd(&metric->attempts, 1ULL);
#endif
#ifndef TLC_INVARIANT_MEASURE_NO_REUSE
            const int root = (int)((operand >> 42) & 127) - 1;
            const bool cross = (operand & (1LL << 49)) != 0;
            const int local = (int)((operand >> 35) & 127) - 1;
            const int key = local < 0 ? -1 : (int)localRoots[local];
            const int bit = 1 << site;
            auto* source = cross ? arena->sourceMemo : nullptr;
            if (begin) {
                const bool localHit = (arena->expressionValid & bit)
                        && arena->expressionKeys[site] == key;
                const bool sourceHit = !localHit && source && source->site == program + pc
                        && source->root == currentRoots[root];
                if (localHit || sourceHit) {
                    const int value = localHit ? arena->expressionValues[site] : (source->value ? -2 : -1);
                    const auto result = value < 0 ? gpuTlaBoolSlot(value == -2) : gpuTlaRefSlot(heap, value);
                    if (!gpuTlaPush(stack, &sp, result)) return GPU_TLA_IR_STATUS_STACK_OVERFLOW;
#ifdef TLC_INVARIANT_DIAGNOSTICS
                    if (metric) atomicAdd(localHit ? &metric->localHits : &metric->sourceHits, 1ULL);
                    arena->memoSlot = -1;
#endif
                    pc = (int)operand;
                    break;
                }
            } else if (sp > 0) {
                const auto& result = stack[sp - 1];
                const bool expectedBool = (operand & (1LL << 50)) != 0;
                bool value = false;
                if ((!expectedBool || gpuTlaSlotToBool(result, &value)) &&
                        (result.kind == 0 || result.kind == 1)) {
                    arena->expressionKeys[site] = key;
                    arena->expressionValues[site] = result.kind == 0
                            ? result.ref.offset : (result.boolean ? -2 : -1);
                    arena->expressionValid |= bit;
                    if (source && result.kind == 1) {
                        source->site = program + (int)operand;
                        source->root = (int)currentRoots[root];
                        source->value = result.boolean;
                    }
                }
            }
#endif
            pc += 2;
            break;
        }
        case GPU_TLA_IR_RETURN:
#if GPU_TLA_EVAL_CALLS
            {
                if (callStorage.state->depth != 0) return GPU_TLA_IR_STATUS_BAD_OPCODE;
                gpuTlaCopyCallLocals(originalLocals, localRoots, copiedLocalCount);
            }
#endif
            if (!gpuTlaPop(stack, &sp, &a)) return GPU_TLA_IR_STATUS_STACK_UNDERFLOW;
            if (requireValue) {
                const int status = gpuTlaMaterializeSlot(&a, heap, heapTop, heapWords);
                if (status != GPU_TLA_IR_STATUS_OK) return status;
            }
            if (a.kind == 0) {
                *outOffset = a.ref.offset;
                if (outFingerprint != NULL) {
                    *outFingerprint = (long long) gpuTlaFingerprint(a.ref);
                }
                bool boolResult = false;
                if (gpuTlaSlotToBool(a, &boolResult)) *outBool = boolResult ? 1LL : 0LL;
                else *outBool = 0LL;
            } else {
                *outOffset = -1;
                if (outFingerprint != NULL) {
                    *outFingerprint = gpuTlaMix64(a.boolean ? 1ULL : 0ULL);
                }
                *outBool = a.boolean ? 1LL : 0LL;
            }
            return GPU_TLA_IR_STATUS_OK;
        default:
            return GPU_TLA_IR_STATUS_BAD_OPCODE;
        }
    }
    return GPU_TLA_IR_STATUS_NO_RETURN;
}
