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

    __device__ void add(unsigned long long item) {
        first += newLegacyAppend(0x13198a2e03707344ULL, item);
        second += newLegacyAppend(0xa4093822299f31d0ULL, item);
    }

    __device__ unsigned long long finish(int tag, int count) const {
        return newLegacyAppend(newLegacyAppend(newLegacySeed(tag, count), first), second);
    }
};

__device__ __forceinline__ unsigned long long newLegacyIntervalFingerprint(int low, int high) {
    if (high < low) return NewLegacySums{}.finish(GPU_TLA_TAG_SET_ENUM, 0);
    return newLegacyAppend(newLegacyAppend(newLegacySeed(GPU_TLA_TAG_INTERVAL, 0), low), high);
}

__device__ __forceinline__ bool newLegacyIsMapping(int tag) {
    return tag == GPU_TLA_TAG_TUPLE || tag == GPU_TLA_TAG_FCN_RCD || tag == GPU_TLA_TAG_RECORD;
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

__device__ __noinline__ bool newLegacyEqual(GpuTlaValueRef left, GpuTlaValueRef right);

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

__device__ __noinline__ bool newLegacySetContainsAll(GpuTlaValueRef set, GpuTlaValueRef other) {
    const int count = gpuTlaArity(gpuTlaHeader(set));
    const int otherCount = gpuTlaArity(gpuTlaHeader(other));
    for (int i = 0; i < otherCount; ++i) {
        const auto member = gpuTlaChild(other, i);
        int j = 0;
        while (j < count && !newLegacyEqual(gpuTlaChild(set, j), member)) ++j;
        if (j == count) return false;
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

__device__ __noinline__ bool newLegacyEqual(GpuTlaValueRef left, GpuTlaValueRef right) {
    if (left.offset == right.offset && left.heap == right.heap) return true;
    const auto lh = gpuTlaHeader(left), rh = gpuTlaHeader(right);
    const int lt = gpuTlaTag(lh), rt = gpuTlaTag(rh);
    const int ln = gpuTlaArity(lh), rn = gpuTlaArity(rh);

    if (lt == GPU_TLA_TAG_INTERVAL) {
        if (rt == GPU_TLA_TAG_SET_ENUM) return newLegacyIntervalEqualsSet(left, right);
        if (rt != GPU_TLA_TAG_INTERVAL) return false;
        const auto low = gpuTlaPayload(left, 0), high = gpuTlaPayload(left, 1);
        const auto otherLow = gpuTlaPayload(right, 0), otherHigh = gpuTlaPayload(right, 1);
        return (high < low && otherHigh < otherLow) || (low == otherLow && high == otherHigh);
    }
    if (lt == GPU_TLA_TAG_SET_ENUM) {
        if (rt == GPU_TLA_TAG_INTERVAL) return newLegacyIntervalEqualsSet(right, left);
        return rt == lt && newLegacySetContainsAll(left, right) && newLegacySetContainsAll(right, left);
    }
    if (newLegacyIsMapping(lt)) {
        if (!newLegacyIsMapping(rt) || ln != rn) return false;
        for (int i = 0; i < ln; ++i) {
            GpuSemanticRef key;
            GpuTlaValueRef child;
            newLegacyMappingEntry(left, lt, ln, i, &key, &child);
            bool found = false;
            for (int j = 0; j < rn; ++j) {
                GpuSemanticRef otherKey;
                GpuTlaValueRef otherChild;
                newLegacyMappingEntry(right, rt, rn, j, &otherKey, &otherChild);
                if (!newLegacyKeyEqual(key, otherKey)) continue;
                if (!newLegacyEqual(child, otherChild)) return false;
                found = true;
                break;
            }
            if (!found) return false;
        }
        return true;
    }
    return lt == rt && gpuTlaEqualsDispatch(left, right);
}

struct NewLegacySetSlot {
    unsigned int signature;
    int ordinal;
};

static constexpr int NEW_LEGACY_SET_SLOTS = 512;

__device__ __noinline__ unsigned long long gpuTlaNewLegacyValueFingerprint(GpuTlaValueRef value,
        NewLegacySetSlot* slots, int available);

__device__ __forceinline__ unsigned long long newLegacyChildFingerprint(GpuTlaValueRef value,
        NewLegacySetSlot* slots, int available) {
    unsigned long long hash;
    if (gpuTlaTag(gpuTlaHeader(value)) != GPU_TLA_TAG_INTERVAL && gpuTlaLeafFingerprint(value, &hash)) {
        return hash;
    }
    return gpuTlaNewLegacyValueFingerprint(value, slots, available);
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
        int ordinal, unsigned long long hash, NewLegacySetSlot* slots, int capacity, int unique) {
    if (unique < capacity / 2) {
        // A compact signature only filters comparisons. The ordinal identifies
        // the original value even when distinct members share a signature.
        const auto signature = (unsigned int)hash;
        unsigned int index = signature & (capacity - 1);
        while (slots[index].ordinal >= 0) {
            if (slots[index].signature == signature
                    && newLegacyEqual(child, gpuTlaChild(set, slots[index].ordinal))) return true;
            index = (index + 1) & (capacity - 1);
        }
        slots[index] = {signature, ordinal};
        return false;
    }
    // A large set or deep nesting can exhaust the per-thread workspace.
    for (int i = 0; i < ordinal; ++i) {
        if (newLegacyEqual(child, gpuTlaChild(set, i))) return true;
    }
    return false;
}

__device__ __noinline__ unsigned long long newLegacyGeneralSetFingerprint(GpuTlaValueRef set,
        int count, bool knownUnique, NewLegacySetSlot* slots, int available) {
    int capacity = 0;
    if (!knownUnique) {
        // Power of two, reserving at most half the table for distinct entries.
        while (capacity < 2 * count && capacity * 2 <= available) {
            capacity = capacity == 0 ? 1 : capacity * 2;
        }
        for (int i = 0; i < capacity; ++i) slots[i].ordinal = -1;
    }
    NewLegacySums sums;
    int unique = 0;
    int low = INT_MAX, high = INT_MIN;
    bool integers = true;
    for (int i = 0; i < count; ++i) {
        const auto child = gpuTlaChild(set, i);
        const auto header = gpuTlaHeader(child);
        // Descendants use the remaining slots. Ancestor probes remain live
        // across the recursive call and must keep their own slice.
        const auto hash = newLegacyChildFingerprint(child,
                slots == nullptr ? nullptr : slots + capacity, available - capacity);
        if (!knownUnique && newLegacySetDuplicate(set, child, i, hash, slots, capacity, unique)) continue;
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
        NewLegacySetSlot* slots, int available) {
    const auto header = gpuTlaHeader(value);
    const int tag = gpuTlaTag(header);
    const int count = gpuTlaArity(header);
    if (tag == GPU_TLA_TAG_INTERVAL) {
        return newLegacyIntervalFingerprint((int)gpuTlaPayload(value, 0), (int)gpuTlaPayload(value, 1));
    }
    if (tag == GPU_TLA_TAG_SET_ENUM) {
        unsigned long long hash;
        if (count == 0) return NewLegacySums{}.finish(GPU_TLA_TAG_SET_ENUM, 0);
        if (newLegacyBitmapFingerprint(value, count, &hash)) return hash;
        const bool knownUnique = count == 1 || (gpuTlaAux(header) & GPU_TLA_SET_UNIQUE) != 0;
        if (!knownUnique && slots == nullptr) return newLegacySetFingerprintWithWorkspace(value, count);
        return newLegacyGeneralSetFingerprint(value, count, knownUnique, slots, available);
    }
    if (!newLegacyIsMapping(tag)) return newLegacySeed(tag, count, gpuTlaAux(header));

    NewLegacySums sums;
    for (int i = 0; i < count; ++i) {
        GpuSemanticRef key;
        GpuTlaValueRef child;
        newLegacyMappingEntry(value, tag, count, i, &key, &child);
        sums.add(newLegacyAppend(newLegacyAppend(0x243f6a8885a308d3ULL,
                newLegacyKeyFingerprint(key, slots, available)),
                newLegacyChildFingerprint(child, slots, available)));
    }
    return sums.finish(GPU_TLA_TAG_FCN_RCD, count);
}

template<typename Root>
__device__ unsigned long long gpuTlaNewLegacyStateFingerprint(const long long* heap,
        const Root* roots, int varCount) {
    unsigned long long hash = 0x6a09e667f3bcc909ULL ^ (unsigned long long)varCount;
    for (int i = 0; i < varCount; ++i) {
        hash = newLegacyAppend(hash, newLegacyChildFingerprint({heap, (int)roots[i]}, nullptr, 0));
    }
    return hash;
}
