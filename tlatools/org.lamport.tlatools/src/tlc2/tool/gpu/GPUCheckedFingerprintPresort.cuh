#ifndef TLC_GPU_CHECKED_FINGERPRINT_PRESORT_CUH
#define TLC_GPU_CHECKED_FINGERPRINT_PRESORT_CUH

#ifndef TLC_PRESORT_COUNT
#define TLC_PRESORT_COUNT(metric) ((void)0)
#endif

enum FingerprintTraversalFailure {
    FP_TRAVERSAL_OK, FP_TRAVERSAL_SLOT, FP_TRAVERSAL_SPACE,
    FP_TRAVERSAL_COMPARE, FP_TRAVERSAL_DUPLICATE, FP_TRAVERSAL_TOKEN,
    FP_TRAVERSAL_VALUE
};

struct FingerprintSortSpace {
    int* words;
    int remaining;
};

__device__ GpuSemanticRef fingerprintSortKey(const GpuSemanticRef& value, int index) {
    return semanticHeapRef(value.heap, (int) value.heap[value.offset + 1 + index], value.permutation);
}

// This certificate is deliberately sufficient rather than necessary. Others
// need the original directional comparisons, which may reject only one order.
__device__ bool fingerprintSameOrderedShape(const GpuSemanticRef& left,
        const GpuSemanticRef& right, int depth) {
    if (depth > 128 || semanticTag(left) != semanticTag(right)) return false;
    switch (semanticTag(left)) {
    case GPU_TLA_TAG_INT:
    case GPU_TLA_TAG_BOOL:
    case GPU_TLA_TAG_INTERVAL:
        return dSemanticIdentityMode != 2 || (normalizedShape64(left) && normalizedShape64(right));
    case GPU_TLA_TAG_STRING: {
        int leftToken, rightToken;
        return semanticStringToken(semanticStringId(left), &leftToken)
                && semanticStringToken(semanticStringId(right), &rightToken);
    }
    case GPU_TLA_TAG_MODEL: {
        int leftIndex, rightIndex, leftType, rightType, leftToken, rightToken;
        unsigned long long leftId, rightId;
        return semanticModel(left, &leftIndex, &leftType, &leftId, &leftToken)
                && semanticModel(right, &rightIndex, &rightType, &rightId, &rightToken)
                && leftType == rightType;
    }
    case GPU_TLA_TAG_TUPLE:
    case GPU_TLA_TAG_RECORD: {
        const int size = semanticArity(left);
        if (size != semanticArity(right)) return false;
        const bool record = semanticTag(left) == GPU_TLA_TAG_RECORD;
        for (int i = 0; i < size; ++i) {
            int leftToken, rightToken;
            if (record && (left.heap[left.offset + 1 + i] != right.heap[right.offset + 1 + i]
                    || !semanticStringToken(left.heap[left.offset + 1 + i], &leftToken)
                    || !semanticStringToken(right.heap[right.offset + 1 + i], &rightToken))) return false;
            const auto l = semanticHeapRef(left.heap, left.heap[left.offset + 1 + i + (record ? size : 0)],
                    left.permutation);
            const auto r = semanticHeapRef(right.heap, right.heap[right.offset + 1 + i + (record ? size : 0)],
                    right.permutation);
            if (!fingerprintSameOrderedShape(l, r, depth + 1)) return false;
        }
        return true;
    }
    default:
        return false;
    }
}

struct FingerprintOrder {
    GpuSemanticRef value;
    int* indices;
    int* tokens;
    int count;
    int depth;

    __device__ bool compare(int left, int right, int* result) const {
        TLC_PRESORT_COUNT(orderComparisons);
        if (tokens) {
            *result = (tokens[left] > tokens[right]) - (tokens[left] < tokens[right]);
            return true;
        }
        return semanticCompare(fingerprintSortKey(value, left), fingerprintSortKey(value, right), depth, result);
    }

    __device__ bool less(int left, int right, bool* result) const {
        int comparison;
        if (!compare(left, right, &comparison)) return false;
        *result = comparison < 0 || (comparison == 0 && left < right);
        return true;
    }

    __device__ bool sift(int root, int end) const {
        const int entry = indices[root];
        while (root < end / 2) {
            int child = 2 * root + 1;
            bool smaller;
            if (child + 1 < end) {
                if (!less(indices[child], indices[child + 1], &smaller)) return false;
                if (smaller) ++child;
            }
            if (!less(entry, indices[child], &smaller)) return false;
            if (!smaller) break;
            indices[root] = indices[child];
            root = child;
        }
        indices[root] = entry;
        return true;
    }

    __device__ FingerprintTraversalFailure prepareDirectional(int tag) {
        const int physicalCount = count;
        if (tag == GPU_TLA_TAG_SET_ENUM) {
            count = 0;
            for (int candidate = 0; candidate < physicalCount; ++candidate) {
                bool duplicate = false;
                for (int prior = 0; prior < candidate; ++prior) {
                    int comparison;
                    if (!compare(candidate, prior, &comparison)) return FP_TRAVERSAL_COMPARE;
                    if (!comparison) { duplicate = true; break; }
                }
                if (!duplicate) ++count;
            }
        }
        for (int rank = 0; rank < count; ++rank) {
            int selected = -1;
            for (int candidate = 0; candidate < physicalCount; ++candidate) {
                int comparison;
                if (rank) {
                    if (!compare(candidate, indices[rank - 1], &comparison)) return FP_TRAVERSAL_COMPARE;
                    if (comparison <= 0) continue;
                }
                if (selected < 0) {
                    selected = candidate;
                } else {
                    if (!compare(candidate, selected, &comparison)) return FP_TRAVERSAL_COMPARE;
                    if (comparison < 0) selected = candidate;
                }
            }
            if (selected < 0) return tag == GPU_TLA_TAG_SET_ENUM
                    ? FP_TRAVERSAL_COMPARE : FP_TRAVERSAL_DUPLICATE;
            indices[rank] = selected;
        }
        return FP_TRAVERSAL_OK;
    }

    // RecordValue compares arity first. Equal-arity members must still
    // satisfy the original certificate against a common representative.
    __device__ bool certifiedRecordArities() const {
        if (depth >= 127) return false;
        int representatives[8];
        for (int i = 0; i < 8; ++i) representatives[i] = -1;
        for (int i = 0; i < count; ++i) {
            const auto key = fingerprintSortKey(value, i);
            if (semanticTag(key) != GPU_TLA_TAG_RECORD
                    || (dSemanticIdentityMode == 2 && !normalizedShape64(key))) return false;
            const int arity = semanticArity(key);
            if (arity < 0 || arity >= 8) return false;
            if (representatives[arity] < 0) representatives[arity] = i;
            else if (!fingerprintSameOrderedShape(fingerprintSortKey(value, representatives[arity]), key, depth)) return false;
        }
        return true;
    }

    __device__ FingerprintTraversalFailure prepareUncached(FingerprintSortSpace* space, int tag) {
        if (!count) return FP_TRAVERSAL_OK;
        const bool record = tag == GPU_TLA_TAG_RECORD;
        const int wordsPerEntry = record ? 2 : 1;
        if (count > space->remaining / wordsPerEntry) return FP_TRAVERSAL_SPACE;
        indices = space->words;
        tokens = record ? indices + count : nullptr;
        // Child calls see the unused suffix. Siblings reuse it when they return.
        space->words += wordsPerEntry * count;
        space->remaining -= wordsPerEntry * count;
        for (int index = 0; index < count; ++index) {
            indices[index] = index;
            TLC_PRESORT_COUNT(indicesInitialized);
            if (record) {
                TLC_PRESORT_COUNT(fieldTokens);
                if (!semanticStringToken((unsigned long long) value.heap[value.offset + 1 + index],
                        &tokens[index])) return FP_TRAVERSAL_TOKEN;
            }
        }
        if (!record && count > 1) {
            const auto first = fingerprintSortKey(value, 0);
            for (int i = 1; i < count; ++i) {
                if (!fingerprintSameOrderedShape(first, fingerprintSortKey(value, i), depth)) {
                    if (tag == GPU_TLA_TAG_SET_ENUM && certifiedRecordArities()) break;
                    return prepareDirectional(tag);
                }
            }
        }
        for (int parent = count / 2; parent > 0; --parent) {
            if (!sift(parent - 1, count)) return FP_TRAVERSAL_COMPARE;
        }
        for (int end = count - 1; end > 0; --end) {
            const int greatest = indices[0];
            indices[0] = indices[end];
            indices[end] = greatest;
            if (!sift(0, end)) return FP_TRAVERSAL_COMPARE;
        }
        int unique = 1;
        for (int index = 1; index < count; ++index) {
            int comparison;
            if (!compare(indices[unique - 1], indices[index], &comparison) || comparison > 0) {
                return FP_TRAVERSAL_COMPARE;
            }
            if (comparison == 0) {
                if (tag != GPU_TLA_TAG_SET_ENUM) return FP_TRAVERSAL_DUPLICATE;
            } else {
                indices[unique++] = indices[index];
            }
        }
        count = unique;
        return FP_TRAVERSAL_OK;
    }

    __device__ FingerprintTraversalFailure prepare(FingerprintSortSpace* space, int tag) {
#ifdef TLC_SEGMENT_FINGERPRINT_ORDER_CACHE
        if (count < 2 || count > fingerprintOrderCacheEntries || value.permutation != 0
                || !dFingerprintOrderCache || value.heap != dFingerprintOrderHeap
                || value.offset < 0 || value.offset >= dFingerprintOrderLimit) {
            return prepareUncached(space, tag);
        }
        // A comparison that succeeded at one depth can fail at another.
        const auto key = 2ULL + (static_cast<unsigned long long>(value.offset) << 8U) + depth;
        const auto slot = gpuTlaMix64(key) & (fingerprintOrderCacheSlots - 1);
        auto& entry = dFingerprintOrderCache[slot];
        cuda::atomic_ref<unsigned long long, cuda::thread_scope_device> published(entry.key);
#ifdef TLC_INVARIANT_DIAGNOSTICS
        atomicAdd(&fingerprintOrderCandidates, 1ULL);
#endif
        if (published.load(cuda::memory_order_acquire) == key) {
#ifdef TLC_INVARIANT_DIAGNOSTICS
            atomicAdd(&fingerprintOrderHits, 1ULL);
#endif
            const int wordsPerEntry = tag == GPU_TLA_TAG_RECORD ? 2 : 1;
            if (count > space->remaining / wordsPerEntry) return FP_TRAVERSAL_SPACE;
            // Preserve the exact original workspace bound for descendants.
            space->words += count * wordsPerEntry;
            space->remaining -= count * wordsPerEntry;
            indices = entry.indices;
            count = entry.count;
            return FP_TRAVERSAL_OK;
        }
        const auto result = prepareUncached(space, tag);
        if (result == FP_TRAVERSAL_OK) {
            unsigned long long empty = 0;
            if (published.compare_exchange_strong(empty, 1, cuda::memory_order_relaxed)) {
                entry.count = count;
                for (int i = 0; i < count; ++i) entry.indices[i] = indices[i];
                published.store(key, cuda::memory_order_release);
            }
        }
        return result;
#else
        return prepareUncached(space, tag);
#endif
    }
};

// Both traversal modes use the same scalar encoders. The cursor functions also
// handle the bounded scalar cases without allocating or selecting an entry.
struct PresortPairEncoding {
    GpuSemanticFingerprintPair* pair;
    __device__ bool scalar(const GpuSemanticRef& value, int depth) const {
        return semanticValueFingerprintPair(value, pair, depth);
    }
    __device__ bool container(bool set, int size) const {
        pair->byte(set ? 5U : 9U);
        pair->integer(size);
        return true;
    }
    __device__ bool shape(const GpuSemanticRef&) const { return true; }
};

struct PresortSingleEncoding {
    unsigned long long* fp;
    bool digest;
    __device__ bool scalar(const GpuSemanticRef& value, int depth) const {
        return semanticValueFingerprint(value, *fp, depth, fp, digest);
    }
    __device__ bool container(bool set, int size) const {
        *fp = semanticFpInt(semanticFpByte(*fp, set ? 5U : 9U, digest), size, digest);
        return true;
    }
    __device__ bool shape(const GpuSemanticRef&) const { return true; }
};

struct PresortNormalizedEncoding {
    GpuNormalized64* stream;
    __device__ bool scalar(const GpuSemanticRef& value, int depth) const {
        return normalizedValue64(value, stream, depth);
    }
    __device__ bool container(bool set, int size) const {
        return stream->word(set ? 5 : 6) && stream->word((unsigned int) size);
    }
    __device__ bool shape(const GpuSemanticRef& value) const { return normalizedShape64(value); }
};

template<typename Encoding>
__device__ __noinline__ FingerprintTraversalFailure presortFingerprintValue(
        const GpuSemanticRef& value, Encoding encoding, FingerprintSortSpace space, int depth) {
    if (depth > 128 || !encoding.shape(value)) return FP_TRAVERSAL_VALUE;
    const int tag = semanticTag(value);
    const bool set = tag == GPU_TLA_TAG_SET_ENUM || tag == GPU_TLA_TAG_INTERVAL;
    const bool record = tag == GPU_TLA_TAG_RECORD;
    const bool function = tag == GPU_TLA_TAG_FCN_RCD;
    if (!set && !record && !function && tag != GPU_TLA_TAG_TUPLE) {
        return encoding.scalar(value, depth) ? FP_TRAVERSAL_OK : FP_TRAVERSAL_VALUE;
    }
    const int arity = semanticArity(value);
    const bool indirect = record || tag == GPU_TLA_TAG_SET_ENUM || (function
            && gpuTlaAux(value.heap[value.offset]) == GPU_TLA_FCN_DOMAIN_EXPLICIT);
    if (function && !indirect && arity > 0
            && gpuTlaAux(value.heap[value.offset]) != GPU_TLA_FCN_DOMAIN_INTERVAL) return FP_TRAVERSAL_VALUE;
    if (depth == 128 && (set || arity != 0)) return FP_TRAVERSAL_VALUE;
    FingerprintOrder order = {value, nullptr, nullptr, arity, depth + 2};
    if (indirect) {
        const auto failure = order.prepare(&space, tag);
        if (failure != FP_TRAVERSAL_OK) return failure;
    } else if (tag == GPU_TLA_TAG_INTERVAL && !semanticSetCardinality(value, depth + 1, &order.count)) {
        return FP_TRAVERSAL_VALUE;
    }
    if (!encoding.container(set, order.count)) return FP_TRAVERSAL_VALUE;
    for (int rank = 0; rank < order.count; ++rank) {
        const int index = indirect ? order.indices[rank] : rank;
        if (indirect) { TLC_PRESORT_COUNT(indicesEmitted); }
        GpuSemanticRef key, child;
        if (!indirect && tag != GPU_TLA_TAG_INTERVAL) {
            if (!semanticFunctionPair(value, index, depth + 1, &key, &child)) return FP_TRAVERSAL_VALUE;
        } else if (tag == GPU_TLA_TAG_INTERVAL) {
            child = semanticIntRef((int) ((long long) (int) value.heap[value.offset + 1] + index));
        } else if (set) {
            child = fingerprintSortKey(value, index);
        } else {
            key = record ? semanticStringRef((unsigned long long) value.heap[value.offset + 1 + index])
                    : fingerprintSortKey(value, index);
            child = semanticHeapRef(value.heap, (int) value.heap[value.offset + 1 + arity + index], value.permutation);
        }
        if (!set) {
            const auto failure = presortFingerprintValue(key, encoding, space, depth + 1);
            if (failure != FP_TRAVERSAL_OK) return failure;
        }
        const auto failure = presortFingerprintValue(child, encoding, space, depth + 1);
        if (failure != FP_TRAVERSAL_OK) return failure;
    }
    return FP_TRAVERSAL_OK;
}

#endif
