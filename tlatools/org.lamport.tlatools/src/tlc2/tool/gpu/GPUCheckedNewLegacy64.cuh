// Included after the checked heap and virtual integer/string reference helpers.

__device__ __forceinline__ unsigned long long newLegacyAppend(unsigned long long hash,
        unsigned long long word) {
    return gpuTlaMix64(hash + word);
}

__device__ __forceinline__ unsigned long long newLegacySeed(int tag, int count, unsigned aux = 0) {
    return gpuTlaMix64(gpuTlaTagSalt(tag) ^ (unsigned long long)gpuTlaMakeHeader(tag, count, aux));
}

struct NewLegacySums {
    unsigned long long first = 0, second = 0;

    __device__ void add(unsigned long long item, unsigned long long secondSalt = 0xa4093822299f31d0ULL) {
        first += newLegacyAppend(0x13198a2e03707344ULL, item);
        second += newLegacyAppend(secondSalt, item);
    }

    __device__ unsigned long long finish(int tag, int count) const {
        return newLegacyAppend(newLegacyAppend(newLegacySeed(tag, count), first), second);
    }
};

__host__ __device__ __forceinline__ unsigned long long newLegacyPackInts(int first, int second) {
    return (static_cast<unsigned long long>(static_cast<unsigned int>(first)) << 32)
            | static_cast<unsigned int>(second);
}

__device__ __forceinline__ unsigned long long newLegacyIntervalFingerprint(int low, int high) {
    // Reserve an invalid endpoint pair for the empty set. Mixing the packed
    // endpoints is injective across nonempty intervals and this sentinel.
    constexpr unsigned long long salt = 0x3c6ef372fe94f82bULL;
    const auto endpoints = high < low ? newLegacyPackInts(0, -1) : newLegacyPackInts(low, high);
    return gpuTlaMix64(endpoints ^ salt);
}

// CityHash's Hash128to64 structure, oriented so a fixed prefix is a
// permutation of the next word. Feed the prefix back after mixing both words.
__device__ __forceinline__ unsigned long long newLegacyCombine(
        unsigned long long prefix, unsigned long long word) {
    constexpr unsigned long long multiplier = 0x9ddfea08eb382d69ULL;
    auto first = (word ^ prefix) * multiplier;
    first ^= first >> 47;
    auto second = (prefix ^ first) * multiplier;
    second ^= second >> 47;
    return second * multiplier;
}

// Physical order is sufficient for both commutative hashing and equality lookup.
__device__ __forceinline__ void newLegacyMappingEntry(GpuTlaValueRef value, int tag, int count, int i,
        GpuSemanticRef* key, GpuTlaValueRef* child) {
    int childIndex = count + i;
    if (tag == GPU_TLA_TAG_TUPLE) {
        *key = semanticIntRef(i + 1);
        childIndex = i;
    } else if (tag == GPU_TLA_TAG_RECORD) {
        *key = semanticStringRef(gpuTlaPayload(value, i));
    } else if (gpuTlaAux(gpuTlaHeader(value)) == GPU_TLA_FCN_DOMAIN_INTERVAL) {
        *key = semanticIntRef((int)(gpuTlaPayload(value, 0) + i));
        childIndex = 2 + i;
    } else {
        *key = semanticHeapRef(value.heap, (int)gpuTlaPayload(value, i), 0);
    }
    *child = gpuTlaChild(value, childIndex);
}

struct NewLegacySetSlot {
    unsigned int signature;
    int ordinal;
};

static constexpr int NEW_LEGACY_SET_SLOTS = 512;
static constexpr int NEW_LEGACY_EQUAL_INDEX_THRESHOLD = 32;

// Each tier holds single buffers. A resize reserves its destination
// before releasing its source, including during nested evaluations.
static constexpr int NEW_LEGACY_EXPANDED_SLOTS = 4096;
static constexpr int NEW_LEGACY_SMALL_SLICES = 256;
static constexpr int NEW_LEGACY_MEDIUM_SLICES = 128;
static constexpr int NEW_LEGACY_LARGE_SLICES = 128;
static constexpr int NEW_LEGACY_POOL_SLICES = NEW_LEGACY_SMALL_SLICES
        + NEW_LEGACY_MEDIUM_SLICES + NEW_LEGACY_LARGE_SLICES;
static constexpr int NEW_LEGACY_POOL_SLOTS = 1024 * NEW_LEGACY_SMALL_SLICES
        + 2048 * NEW_LEGACY_MEDIUM_SLICES + 4096 * NEW_LEGACY_LARGE_SLICES;
struct NewLegacyExpansionPool {
    int busy[NEW_LEGACY_POOL_SLICES];
    NewLegacySetSlot storage[NEW_LEGACY_POOL_SLOTS];
};
__device__ NewLegacyExpansionPool* dNewLegacyExpansion = nullptr;

#ifdef TLC_NEW_LEGACY_DIAGNOSTICS
struct NewLegacyTableCounters {
    unsigned long long physical[12], distinct[12], tables, grows, growFailures, nestedFailures;
    unsigned long long fallbacks, comparisons, probes, searches, maxProbe, maxDistinct;
    unsigned long long activeLeases, maxLeases, activeBytes, maxBytes;
};
__device__ NewLegacyTableCounters dNewLegacyTableCounters;

__device__ int newLegacySizeBucket(int count) {
    return min(11, count < 2 ? count : 32 - __clz(count - 1));
}
#define NEW_LEGACY_DIAGNOSTIC(code) do { code; } while (false)
#else
#define NEW_LEGACY_DIAGNOSTIC(code) do {} while (false)
#endif

struct NewLegacyExpansionLease {
    int* busy = nullptr;
    NewLegacySetSlot* storage = nullptr;
    int slots = 0;

    NewLegacyExpansionLease() = default;
    NewLegacyExpansionLease(const NewLegacyExpansionLease&) = delete;
    NewLegacyExpansionLease& operator=(const NewLegacyExpansionLease&) = delete;

    __device__ bool acquire(const int wanted) {
        auto* pool = dNewLegacyExpansion;
        if (!pool || wanted > NEW_LEGACY_EXPANDED_SLOTS) return false;
        slots = max(1024, wanted);
        const int mediumOffset = NEW_LEGACY_SMALL_SLICES * 1024;
        const int largeOffset = mediumOffset + NEW_LEGACY_MEDIUM_SLICES * 2048;
        const int firstSlot = slots == 1024 ? 0 : slots == 2048
                ? NEW_LEGACY_SMALL_SLICES : NEW_LEGACY_SMALL_SLICES + NEW_LEGACY_MEDIUM_SLICES;
        const int firstWord = slots == 1024 ? 0 : slots == 2048 ? mediumOffset : largeOffset;
        const unsigned count = slots == 1024 ? NEW_LEGACY_SMALL_SLICES : slots == 2048
                ? NEW_LEGACY_MEDIUM_SLICES : NEW_LEGACY_LARGE_SLICES;
        const unsigned lane = blockIdx.x * blockDim.x + threadIdx.x;
        const unsigned first = (lane + (lane >> 7)) & (count - 1);
        for (unsigned attempt = 0; attempt < 8; ++attempt) {
            const auto index = (first + attempt) & (count - 1);
            auto* candidate = &pool->busy[firstSlot + index];
            cuda::atomic_ref<int, cuda::thread_scope_device> lock(*candidate);
            int empty = 0;
            if (lock.compare_exchange_strong(empty, 1, cuda::memory_order_acquire, cuda::memory_order_relaxed)) {
                busy = candidate;
                storage = pool->storage + firstWord + index * slots;
                NEW_LEGACY_DIAGNOSTIC({
                    const auto active = atomicAdd(&dNewLegacyTableCounters.activeLeases, 1ULL) + 1;
                    atomicMax(&dNewLegacyTableCounters.maxLeases, active);
                    const auto bytes = (unsigned long long) slots * sizeof(NewLegacySetSlot);
                    const auto activeBytes = atomicAdd(&dNewLegacyTableCounters.activeBytes, bytes) + bytes;
                    atomicMax(&dNewLegacyTableCounters.maxBytes, activeBytes);
                });
                return true;
            }
        }
        return false;
    }

    __device__ void replace(NewLegacyExpansionLease& other) {
        release();
        busy = other.busy;
        storage = other.storage;
        slots = other.slots;
        other.busy = nullptr;
    }

    __device__ void release() {
        if (!busy) return;
        NEW_LEGACY_DIAGNOSTIC({
            atomicAdd(&dNewLegacyTableCounters.activeLeases, ~0ULL);
            atomicAdd(&dNewLegacyTableCounters.activeBytes, 0ULL - (unsigned long long) slots * sizeof(NewLegacySetSlot));
        });
        cuda::atomic_ref<int, cuda::thread_scope_device>(*busy).store(0, cuda::memory_order_release);
        busy = nullptr;
    }

    __device__ ~NewLegacyExpansionLease() { release(); }
};

__device__ __noinline__ bool newLegacyGrowTable(NewLegacySetSlot*& slots, int& capacity,
        NewLegacyExpansionLease& lease) {
    const int nextCapacity = max(1024, capacity * 2);
    NewLegacyExpansionLease next;
    if (!next.acquire(nextCapacity)) {
        NEW_LEGACY_DIAGNOSTIC(atomicAdd(&dNewLegacyTableCounters.growFailures, 1ULL));
        return false;
    }
    auto* expanded = next.storage;
    for (int i = 0; i < nextCapacity; ++i) expanded[i].ordinal = -1;
    const unsigned mask = nextCapacity - 1;
    for (int i = 0; i < capacity; ++i) {
        const auto slot = slots[i];
        if (slot.ordinal < 0) continue;
        unsigned index = slot.signature & mask;
        while (expanded[index].ordinal >= 0) index = (index + 1) & mask;
        expanded[index] = slot;
    }
    lease.replace(next);
    slots = expanded;
    capacity = nextCapacity;
    NEW_LEGACY_DIAGNOSTIC(atomicAdd(&dNewLegacyTableCounters.grows, 1ULL));
    return true;
}

__device__ __noinline__ unsigned long long gpuTlaNewLegacyValueFingerprint(GpuTlaValueRef value,
        long long header, NewLegacySetSlot* slots, int available);

__device__ __forceinline__ unsigned long long newLegacyChildFingerprint(GpuTlaValueRef value,
        long long header, NewLegacySetSlot* slots, int available) {
    unsigned long long hash;
    if (gpuTlaTag(header) != GPU_TLA_TAG_INTERVAL && gpuTlaLeafFingerprint(value, header, &hash)) {
        return hash;
    }
    return gpuTlaNewLegacyValueFingerprint(value, header, slots, available);
}

__device__ __forceinline__ unsigned long long newLegacyChildFingerprint(GpuTlaValueRef value,
        NewLegacySetSlot* slots, int available) {
    return newLegacyChildFingerprint(value, gpuTlaHeader(value), slots, available);
}

__device__ __forceinline__ unsigned long long newLegacyKeyFingerprint(const GpuSemanticRef& key,
        NewLegacySetSlot* slots, int available) {
    if (key.virtualTag == GPU_TLA_TAG_INT) {
        return newLegacySeed(GPU_TLA_TAG_INT, 0, (unsigned int)key.virtualInt);
    }
    if (key.virtualTag == GPU_TLA_TAG_STRING) {
        const auto id = key.virtualString;
        return gpuTlaMix64(newLegacySeed(GPU_TLA_TAG_STRING, 0, (unsigned int)id) ^ gpuTlaMix64(id));
    }
    return newLegacyChildFingerprint({key.heap, key.offset}, slots, available);
}

__device__ __forceinline__ bool newLegacyKeyEqual(const GpuSemanticRef& left,
        const GpuSemanticRef& right) {
    const int tag = semanticTag(left);
    if (tag == GPU_TLA_TAG_INT) {
        return semanticTag(right) == tag && semanticIntValue(left) == semanticIntValue(right);
    }
    if (tag == GPU_TLA_TAG_STRING) {
        return semanticTag(right) == tag && semanticStringId(left) == semanticStringId(right);
    }
    return right.virtualTag < 0
            && newLegacyEqual({left.heap, left.offset}, {right.heap, right.offset});
}

__device__ __noinline__ bool newLegacyEqualRecords(GpuTlaValueRef left, GpuTlaValueRef right, int count);

__device__ __noinline__ bool newLegacySetContainsAll(GpuTlaValueRef set, GpuTlaValueRef other) {
    const int count = gpuTlaArity(gpuTlaHeader(set));
    const int otherCount = gpuTlaArity(gpuTlaHeader(other));
    for (int i = 0; i < otherCount; ++i) {
        const auto member = gpuTlaChild(other, i);
        const auto header = gpuTlaHeader(member);
        int j = 0;
        for (; j < count; ++j) {
            const auto candidate = gpuTlaChild(set, j);
            if (member.offset == candidate.offset && member.heap == candidate.heap) break;
            const auto candidateHeader = gpuTlaHeader(candidate);
            if (gpuTlaTag(header) == GPU_TLA_TAG_RECORD && gpuTlaTag(candidateHeader) == GPU_TLA_TAG_RECORD) {
                const int fields = gpuTlaArity(header);
                if (fields == gpuTlaArity(candidateHeader) && newLegacyEqualRecords(member, candidate, fields)) break;
            } else if (newLegacyEqual(member, candidate)) {
                break;
            }
        }
        if (j == count) return false;
    }
    return true;
}

// Both operands already have distinct members and equal cardinality.
__device__ __noinline__ bool newLegacyEqualUniqueSets(GpuTlaValueRef left, GpuTlaValueRef right, int count) {
    NewLegacySetSlot slots[NEW_LEGACY_SET_SLOTS];
    int capacity = 1;
    while (capacity < 2 * count) capacity *= 2;
    for (int i = 0; i < capacity; ++i) slots[i].ordinal = -1;
    const unsigned mask = capacity - 1;
    for (int i = 0; i < count; ++i) {
        const auto signature = (unsigned)newLegacyChildFingerprint(gpuTlaChild(left, i), nullptr, 0);
        unsigned index = signature & mask;
        while (slots[index].ordinal >= 0) index = (index + 1) & mask;
        slots[index] = {signature, i};
    }
    for (int i = 0; i < count; ++i) {
        const auto child = gpuTlaChild(right, i);
        const auto signature = (unsigned)newLegacyChildFingerprint(child, nullptr, 0);
        unsigned index = signature & mask;
        while (slots[index].ordinal >= 0 && (slots[index].signature != signature
                || !newLegacyEqual(child, gpuTlaChild(left, slots[index].ordinal)))) {
            index = (index + 1) & mask;
        }
        if (slots[index].ordinal < 0) return false;
    }
    return true;
}

__device__ bool newLegacyIntervalEqualsSet(GpuTlaValueRef interval, GpuTlaValueRef set) {
    const long long low = gpuTlaPayload(interval, 0);
    const long long high = gpuTlaPayload(interval, 1);
    const long long size = high < low ? 0 : high - low + 1;
    const int count = gpuTlaArity(gpuTlaHeader(set));
    if (size == 0 || size > count) return size == count;
    const bool knownUnique = (gpuTlaAux(gpuTlaHeader(set)) & GPU_TLA_SET_UNIQUE) != 0;
    if (knownUnique && size != count) return false;

    int unique = 0;
    unsigned long long bits = 0;
    for (int i = 0; i < count; ++i) {
        const auto header = gpuTlaHeader(gpuTlaChild(set, i));
        const long long number = gpuTlaSignedAux(header);
        if (gpuTlaTag(header) != GPU_TLA_TAG_INT || number < low || number > high) return false;
        if (knownUnique) {
            ++unique;
        } else if (size <= 64) {
            bits |= 1ULL << (number - low);
        } else {
            int j = 0;
            while (j < i && gpuTlaHeader(gpuTlaChild(set, j)) != header) ++j;
            unique += j == i;
        }
    }
    return (!knownUnique && size <= 64 ? __popcll(bits) : unique) == size;
}

__device__ __forceinline__ bool newLegacyEqualChild(GpuTlaValueRef left, GpuTlaValueRef right) {
    if (left.offset == right.offset && left.heap == right.heap) return true;
    bool handled = false;
    const bool equal = gpuTlaTryLeafEquals(left, right, &handled);
    return handled ? equal : newLegacyEqual(left, right);
}

__device__ bool newLegacyEqualChildren(GpuTlaValueRef left, GpuTlaValueRef right,
        int count, int leftStart = 0, int rightStart = 0) {
    for (int i = 0; i < count; ++i) {
        if (!newLegacyEqualChild(gpuTlaChild(left, leftStart + i), gpuTlaChild(right, rightStart + i))) return false;
    }
    return true;
}

__device__ __forceinline__ bool newLegacyEntryMatches(GpuTlaValueRef mapping, int tag, int count,
        int index, const GpuSemanticRef& key, GpuTlaValueRef child) {
    GpuSemanticRef otherKey;
    GpuTlaValueRef otherChild;
    newLegacyMappingEntry(mapping, tag, count, index, &otherKey, &otherChild);
    return newLegacyKeyEqual(key, otherKey) && newLegacyEqualChild(child, otherChild);
}

__device__ __noinline__ bool newLegacyEqualMappingIndex(GpuTlaValueRef left, GpuTlaValueRef right,
        int leftTag, int rightTag, int count, int start) {
    NewLegacySetSlot slots[NEW_LEGACY_SET_SLOTS];
    int capacity = 1;
    while (capacity < 2 * (count - start)) capacity *= 2;
    // -1 is empty. -2 marks a consumed entry while preserving its probe chain.
    for (int i = 0; i < capacity; ++i) slots[i].ordinal = -1;
    const unsigned mask = capacity - 1;
    for (int i = start; i < count; ++i) {
        GpuSemanticRef key;
        GpuTlaValueRef value;
        newLegacyMappingEntry(right, rightTag, count, i, &key, &value);
        const auto signature = (unsigned)newLegacyKeyFingerprint(key, nullptr, 0);
        unsigned index = signature & mask;
        while (slots[index].ordinal != -1) index = (index + 1) & mask;
        slots[index] = {signature, i};
    }
    for (int i = start; i < count; ++i) {
        GpuSemanticRef key;
        GpuTlaValueRef value;
        newLegacyMappingEntry(left, leftTag, count, i, &key, &value);
        const auto signature = (unsigned)newLegacyKeyFingerprint(key, nullptr, 0);
        unsigned index = signature & mask;
        while (slots[index].ordinal != -1) {
            if (slots[index].ordinal >= 0 && slots[index].signature == signature
                    && newLegacyEntryMatches(right, rightTag, count, slots[index].ordinal, key, value)) break;
            index = (index + 1) & mask;
        }
        if (slots[index].ordinal == -1) return false;
        slots[index].ordinal = -2;
    }
    return true;
}

__device__ __noinline__ bool newLegacyEqualMappingEntries(GpuTlaValueRef left, GpuTlaValueRef right,
        int leftTag, int rightTag, int count, int start = 0) {
    for (int i = start; i < count; ++i) {
        GpuSemanticRef key;
        GpuTlaValueRef child;
        newLegacyMappingEntry(left, leftTag, count, i, &key, &child);
        if (newLegacyEntryMatches(right, rightTag, count, i, key, child)) continue;

        const int remaining = count - i;
        if (remaining >= NEW_LEGACY_EQUAL_INDEX_THRESHOLD && remaining <= NEW_LEGACY_SET_SLOTS / 2) {
            return newLegacyEqualMappingIndex(left, right, leftTag, rightTag, count, i);
        }

        // The aligned prefix has already matched. Compare entry multiplicities
        // in the rest so even a physical duplicate cannot hide a missing key.
        for (int j = i; j < count; ++j) {
            newLegacyMappingEntry(left, leftTag, count, j, &key, &child);
            int occurrences = 1;
            for (int k = i; k < j; ++k) {
                if (newLegacyEntryMatches(left, leftTag, count, k, key, child)) ++occurrences;
            }
            for (int k = i; k < count && occurrences != 0; ++k) {
                if (newLegacyEntryMatches(right, rightTag, count, k, key, child)) --occurrences;
            }
            if (occurrences != 0) return false;
        }
        return true;
    }
    return true;
}

__device__ __noinline__ bool newLegacyEqualRecords(GpuTlaValueRef left, GpuTlaValueRef right, int count) {
    for (int i = 0; i < count; ++i) {
        const auto field = gpuTlaPayload(left, i);
        if (field == gpuTlaPayload(right, i)
                && newLegacyEqualChild(gpuTlaChild(left, count + i), gpuTlaChild(right, count + i))) continue;
        // Each pair in the prefix matched. A rearrangement can only match
        // this entry at a later occurrence of the same field.
        for (int j = i + 1; j < count; ++j) {
            if (field == gpuTlaPayload(right, j)) {
                return newLegacyEqualMappingEntries(left, right, GPU_TLA_TAG_RECORD,
                        GPU_TLA_TAG_RECORD, count, i);
            }
        }
        return false;
    }
    return true;
}

__device__ bool newLegacyEqualDenseDomain(GpuTlaValueRef dense, bool interval,
        GpuTlaValueRef explicitMap, int count) {
    const long long low = interval ? gpuTlaPayload(dense, 0) : 1;
    unsigned long long seen = 0;
    for (int i = 0; i < count; ++i) {
        const auto key = gpuTlaHeader(gpuTlaChild(explicitMap, i));
        if (gpuTlaTag(key) != GPU_TLA_TAG_INT) return false;
        const long long index = (long long)gpuTlaSignedAux(key) - low;
        if (index < 0 || index >= count) return false;
        const auto bit = 1ULL << index;
        if ((seen & bit) != 0) return false;
        seen |= bit;
        if (!newLegacyEqualChild(gpuTlaChild(dense, (interval ? 2 : 0) + (int)index),
                gpuTlaChild(explicitMap, count + i))) return false;
    }
    return true;
}

__device__ __noinline__ bool newLegacyEqual(GpuTlaValueRef left, GpuTlaValueRef right) {
    if (left.offset == right.offset && left.heap == right.heap) return true;
    const auto lh = gpuTlaHeader(left), rh = gpuTlaHeader(right);
    const int lt = gpuTlaTag(lh), rt = gpuTlaTag(rh);
    const int ln = gpuTlaArity(lh), rn = gpuTlaArity(rh);

    if (lt == GPU_TLA_TAG_INTERVAL) {
        if (rt == GPU_TLA_TAG_SET_ENUM) return newLegacyIntervalEqualsSet(left, right);
        return rt == lt && gpuTlaEqualIntervalEndpoints(left, right);
    }
    if (lt == GPU_TLA_TAG_SET_ENUM) {
        if (rt == GPU_TLA_TAG_INTERVAL) return newLegacyIntervalEqualsSet(right, left);
        if (rt != lt) return false;
        if (ln == 0 || rn == 0) return ln == rn;
        const bool leftUnique = (gpuTlaAux(lh) & GPU_TLA_SET_UNIQUE) != 0;
        const bool rightUnique = (gpuTlaAux(rh) & GPU_TLA_SET_UNIQUE) != 0;
        if ((leftUnique && ln > rn) || (rightUnique && rn > ln)) return false;
        if (ln == rn) {
            if (newLegacyEqualChildren(left, right, ln)) return true;
            if (leftUnique && rightUnique && ln >= NEW_LEGACY_EQUAL_INDEX_THRESHOLD
                    && ln <= NEW_LEGACY_SET_SLOTS / 2) return newLegacyEqualUniqueSets(left, right, ln);
        }
        return newLegacySetContainsAll(left, right)
                && ((leftUnique && rightUnique) || newLegacySetContainsAll(right, left));
    }
    if (gpuTlaIsMapping(lt)) {
        if (!gpuTlaIsMapping(rt) || ln != rn) return false;
        if (ln == 0) return true;
        if (lt == GPU_TLA_TAG_RECORD && rt == GPU_TLA_TAG_RECORD) return newLegacyEqualRecords(left, right, ln);
        const bool leftInterval = lt == GPU_TLA_TAG_FCN_RCD && gpuTlaAux(lh) == GPU_TLA_FCN_DOMAIN_INTERVAL;
        const bool rightInterval = rt == GPU_TLA_TAG_FCN_RCD && gpuTlaAux(rh) == GPU_TLA_FCN_DOMAIN_INTERVAL;
        const bool leftDense = lt == GPU_TLA_TAG_TUPLE || leftInterval;
        const bool rightDense = rt == GPU_TLA_TAG_TUPLE || rightInterval;
        if (leftDense && rightDense) {
            const auto leftLow = leftInterval ? gpuTlaPayload(left, 0) : 1;
            const auto rightLow = rightInterval ? gpuTlaPayload(right, 0) : 1;
            return leftLow == rightLow && newLegacyEqualChildren(left, right, ln,
                    leftInterval ? 2 : 0, rightInterval ? 2 : 0);
        }
        if (ln <= 64) {
            if (leftDense && rt == GPU_TLA_TAG_FCN_RCD) return newLegacyEqualDenseDomain(left, leftInterval, right, ln);
            if (rightDense && lt == GPU_TLA_TAG_FCN_RCD) return newLegacyEqualDenseDomain(right, rightInterval, left, ln);
        }
        return newLegacyEqualMappingEntries(left, right, lt, rt, ln);
    }
    // Leaf comparison never calls back into the mode-specific comparator.
    bool handled = false;
    return lt == rt && gpuTlaTryLeafEquals(left, right, &handled);
}

__device__ bool newLegacyBitmapFingerprint(GpuTlaValueRef set, int count,
        unsigned long long* hash) {
    int low = 0, high = 0;
    unsigned long long bits = 0;
    for (int i = 0; i < count; ++i) {
        const auto header = gpuTlaHeader(gpuTlaChild(set, i));
        if (gpuTlaTag(header) != GPU_TLA_TAG_INT) return false;
        const int number = gpuTlaSignedAux(header);
        if (i == 0) low = high = number;
        if (number < low) {
            if ((long long)high - number >= 64) return false;
            bits <<= (long long)low - number;
            low = number;
        }
        if ((long long)number - low >= 64) return false;
        if (number > high) high = number;
        bits |= 1ULL << ((long long)number - low);
    }
    const int unique = __popcll(bits);
    if (unique == (long long)high - low + 1) {
        *hash = newLegacyIntervalFingerprint(low, high);
    } else {
        NewLegacySums sums;
        while (bits != 0) {
            const int bit = __ffsll(bits) - 1;
            sums.add(newLegacySeed(GPU_TLA_TAG_INT, 0, (unsigned int)((long long)low + bit)));
            bits &= bits - 1;
        }
        *hash = sums.finish(GPU_TLA_TAG_SET_ENUM, unique);
    }
    return true;
}

__device__ __forceinline__ bool newLegacySetDuplicate(GpuTlaValueRef set, GpuTlaValueRef child,
        int ordinal, unsigned long long hash, NewLegacySetSlot*& slots, int& capacity, int unique,
        NewLegacyExpansionLease& lease, bool& canGrow, bool nested) {
    const auto signature = (unsigned int)hash;
    unsigned index = 0;
#ifdef TLC_NEW_LEGACY_DIAGNOSTICS
    unsigned long long probes = 0;
#endif
    bool duplicate = false;
    if (capacity > 0) {
        index = signature & (capacity - 1);
        NEW_LEGACY_DIAGNOSTIC(++probes);
        while (slots[index].ordinal >= 0) {
            if (slots[index].signature == signature
                    && newLegacyEqual(child, gpuTlaChild(set, slots[index].ordinal))) {
                duplicate = true;
                break;
            }
            index = (index + 1) & (capacity - 1);
            NEW_LEGACY_DIAGNOSTIC(++probes);
        }
    }
    if (!duplicate && unique >= capacity / 2 && canGrow) {
        canGrow = newLegacyGrowTable(slots, capacity, lease);
        NEW_LEGACY_DIAGNOSTIC(if (!canGrow && nested)
                atomicAdd(&dNewLegacyTableCounters.nestedFailures, 1ULL));
        if (canGrow) {
            index = signature & (capacity - 1);
            NEW_LEGACY_DIAGNOSTIC(++probes);
            while (slots[index].ordinal >= 0) {
                index = (index + 1) & (capacity - 1);
                NEW_LEGACY_DIAGNOSTIC(++probes);
            }
        }
    }
    NEW_LEGACY_DIAGNOSTIC({
        atomicAdd(&dNewLegacyTableCounters.probes, probes);
        atomicAdd(&dNewLegacyTableCounters.searches, 1ULL);
        atomicMax(&dNewLegacyTableCounters.maxProbe, probes);
    });
    if (duplicate) return true;
    if (unique < capacity / 2) {
        slots[index] = {signature, ordinal};
        return false;
    }
    NEW_LEGACY_DIAGNOSTIC(atomicAdd(&dNewLegacyTableCounters.fallbacks, 1ULL));
    for (int i = 0; i < ordinal; ++i) {
        NEW_LEGACY_DIAGNOSTIC(atomicAdd(&dNewLegacyTableCounters.comparisons, 1ULL));
        if (newLegacyEqual(child, gpuTlaChild(set, i))) return true;
    }
    return false;
}

__device__ __noinline__ unsigned long long newLegacyGeneralSetFingerprint(GpuTlaValueRef set,
        int count, bool knownUnique, NewLegacySetSlot* slots, int available) {
    int capacity = 0;
    NewLegacyExpansionLease lease;
    auto* table = slots;
    bool canGrow = true;
    if (!knownUnique) {
        NEW_LEGACY_DIAGNOSTIC({
            atomicAdd(&dNewLegacyTableCounters.tables, 1ULL);
            atomicAdd(&dNewLegacyTableCounters.physical[newLegacySizeBucket(count)], 1ULL);
        });
        // Power of two, reserving at most half the table for distinct entries.
        while (capacity < 2 * count && capacity * 2 <= available) {
            capacity = capacity == 0 ? 1 : capacity * 2;
        }
        for (int i = 0; i < capacity; ++i) slots[i].ordinal = -1;
    }
    // Retain the original slice reservation even if this level migrates to the pool.
    const int reserved = capacity;
    NewLegacySums sums;
    int unique = 0;
    int low = INT_MAX, high = INT_MIN;
    bool integers = true;
    for (int i = 0; i < count; ++i) {
        const auto child = gpuTlaChild(set, i);
        const auto header = gpuTlaHeader(child);
        // Descendants use the remaining slots. Ancestor probes remain live
        // across the recursive call and must keep their own slice.
        const auto hash = newLegacyChildFingerprint(child, header,
                slots == nullptr ? nullptr : slots + reserved, available - reserved);
        if (!knownUnique) {
            const bool nested = reserved < NEW_LEGACY_SET_SLOTS && available < NEW_LEGACY_SET_SLOTS;
            if (newLegacySetDuplicate(set, child, i, hash, table, capacity, unique, lease, canGrow, nested)) continue;
        }
        ++unique;
        sums.add(hash);
        if (gpuTlaTag(header) == GPU_TLA_TAG_INT) {
            const int number = gpuTlaSignedAux(header);
            low = min(low, number);
            high = max(high, number);
        } else {
            integers = false;
        }
    }
    NEW_LEGACY_DIAGNOSTIC(if (!knownUnique) {
        atomicAdd(&dNewLegacyTableCounters.distinct[newLegacySizeBucket(unique)], 1ULL);
        atomicMax(&dNewLegacyTableCounters.maxDistinct, (unsigned long long)unique);
    });
    if (integers && unique == (long long)high - low + 1) {
        return newLegacyIntervalFingerprint(low, high);
    }
    return sums.finish(GPU_TLA_TAG_SET_ENUM, unique);
}

__device__ __noinline__ unsigned long long newLegacySetFingerprintWithWorkspace(
        GpuTlaValueRef set, int count) {
    NewLegacySetSlot slots[NEW_LEGACY_SET_SLOTS];
    return newLegacyGeneralSetFingerprint(set, count, false, slots, NEW_LEGACY_SET_SLOTS);
}

__device__ __noinline__ unsigned long long gpuTlaNewLegacyValueFingerprint(GpuTlaValueRef value,
        long long header, NewLegacySetSlot* slots, int available) {
    const int tag = gpuTlaTag(header);
    const int count = gpuTlaArity(header);
    if (tag == GPU_TLA_TAG_INTERVAL) {
        return newLegacyIntervalFingerprint((int)gpuTlaPayload(value, 0), (int)gpuTlaPayload(value, 1));
    }
    if (tag == GPU_TLA_TAG_SET_ENUM) {
        unsigned long long hash;
        if (count == 0) return newLegacyIntervalFingerprint(0, -1);
        if (newLegacyBitmapFingerprint(value, count, &hash)) return hash;
        const bool knownUnique = count == 1 || (gpuTlaAux(header) & GPU_TLA_SET_UNIQUE) != 0;
        if (!knownUnique && slots == nullptr) return newLegacySetFingerprintWithWorkspace(value, count);
        return newLegacyGeneralSetFingerprint(value, count, knownUnique, slots, available);
    }
    if (!gpuTlaIsMapping(tag)) return newLegacySeed(tag, count, gpuTlaAux(header));

    NewLegacySums sums;
    int previousOffset = -1;
    unsigned long long previousValueHash = 0;
    for (int i = 0; i < count; ++i) {
        GpuSemanticRef key;
        GpuTlaValueRef child;
        newLegacyMappingEntry(value, tag, count, i, &key, &child);
        const auto childHeader = gpuTlaHeader(child);
        if (gpuTlaTag(childHeader) == GPU_TLA_TAG_INT && semanticTag(key) == GPU_TLA_TAG_INT) {
            const auto words = newLegacyPackInts(semanticIntValue(key), gpuTlaSignedAux(childHeader));
            const auto item = gpuTlaMix64(words ^ 0xbb67ae8584caa73bULL);
            // The one-entry mapping retains the complete packed integer pair.
            if (count == 1) return item;
            sums.add(item, 0x082efa98ec4e6c89ULL);
        } else {
            const auto keyWord = newLegacyKeyFingerprint(key, slots, available) ^ 0x243f6a8885a308d3ULL;
            if (child.offset != previousOffset) {
                previousValueHash = newLegacyChildFingerprint(child, childHeader, slots, available);
                previousOffset = child.offset;
            }
            const auto valueWord = previousValueHash ^ 0x452821e638d01377ULL;
            const auto item = newLegacyCombine(keyWord, valueWord);
            if (count == 1) return gpuTlaMix64(item ^ 0x3bd39e10cb0ef593ULL);
            sums.add(item);
        }
    }
    return sums.finish(GPU_TLA_TAG_FCN_RCD, count);
}

template<typename Root>
__device__ unsigned long long gpuTlaNewLegacyStateFingerprint(const long long* heap,
        const Root* roots, int varCount) {
    if (varCount == 1) {
        const auto word = newLegacyChildFingerprint({heap, (int)roots[0]}, nullptr, 0);
        return gpuTlaMix64(word ^ 0xa54ff53a5f1d36f1ULL);
    }
    unsigned long long hash = 0x6a09e667f3bcc909ULL ^ (unsigned long long)varCount;
    constexpr unsigned long long firstPosition = 0x9b05688c2b3e6c1fULL;
    constexpr unsigned long long step = 0x9e3779b97f4a7c15ULL;
    if (varCount == 2) {
        const GpuTlaValueRef left{heap, (int)roots[0]};
        const GpuTlaValueRef right{heap, (int)roots[1]};
        const auto first = gpuTlaHeader(left);
        const auto second = gpuTlaHeader(right);
        if (gpuTlaTag(first) == GPU_TLA_TAG_INT && gpuTlaTag(second) == GPU_TLA_TAG_INT) {
            // This branch uses all 64 bits of the key space. Its injectivity
            // applies within the two-integer shape.
            const auto words = newLegacyPackInts(gpuTlaSignedAux(first), gpuTlaSignedAux(second));
            return gpuTlaMix64(words ^ 0x510e527fade682d1ULL);
        }
        hash = newLegacyCombine(hash, newLegacyChildFingerprint(left, first, nullptr, 0) ^ firstPosition);
        return newLegacyCombine(hash,
                newLegacyChildFingerprint(right, second, nullptr, 0) ^ (firstPosition + step));
    }

    unsigned long long position = firstPosition;
    for (int i = 0; i < varCount; ++i) {
        const auto word = newLegacyChildFingerprint({heap, (int)roots[i]}, nullptr, 0);
        hash = newLegacyCombine(hash, word ^ position);
        position += step;
    }
    return hash;
}
