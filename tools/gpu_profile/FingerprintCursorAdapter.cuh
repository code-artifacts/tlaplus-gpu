// Intentionally included once per isolated baseline/candidate namespace.
namespace CURSOR_ADAPTER {
using namespace CURSOR_SEMANTIC;

__device__ void evaluate(const long long* heap, int root, int permutation,
        int mode, int depth, FingerprintResult* out) {
    *out = FingerprintResult{};
#if CURSOR_COUNTS
    counts = Counts{};
#endif
    const GpuSemanticRef value = semanticHeapRef(heap, root, permutation);
    if (mode == 0) {
        GpuSemanticFingerprintPair pair = {dSemanticFpPolynomial, 0xcbf29ce484222325ULL};
        out->valid = semanticValueFingerprintPair(value, &pair, depth);
        out->fp = pair.fp;
        out->digest = pair.digest;
    } else if (mode == 1 || mode == 2) {
        out->valid = semanticValueFingerprint(value,
                mode == 1 ? dSemanticFpPolynomial : 0xcbf29ce484222325ULL,
                depth, &out->fp, mode == 2);
    } else if (mode == 3) {
        GpuNormalized64 stream;
        out->valid = normalizedValue64(value, &stream, depth);
        out->fp = stream.finish();
    } else {
        const long long roots[] = {root, root};
        out->valid = semanticCanonicalFingerprint(heap, roots, 2, &out->fp,
                mode == 4 ? &out->digest : nullptr);
    }
#if CURSOR_COUNTS
    out->counts = counts;
#endif
}

__device__ void sequence(const long long* heap, int root, int permutation,
        OrderResult* out) {
    *out = OrderResult{};
#if CURSOR_COUNTS
    counts = Counts{};
#endif
    const GpuSemanticRef ref = semanticHeapRef(heap, root, permutation);
    const int size = semanticArity(ref);
    bool havePrevious = false;
    GpuSemanticRef previous = semanticIntRef(0);
    int previousToken = 0;
    out->valid = size <= 32;
    for (int ordinal = 0; out->valid && ordinal < size; ++ordinal) {
        GpuSemanticRef key, child;
#if CURSOR_CANDIDATE
        const bool valid = semanticTag(ref) == GPU_TLA_TAG_RECORD
                ? semanticRecordNext(ref, havePrevious, previousToken, &previousToken, &key, &child)
                : semanticFunctionNext(ref, ordinal, havePrevious, previous, 1, &key, &child);
#else
        const bool valid = semanticFunctionPair(ref, ordinal, 1, &key, &child);
#endif
        if (!valid) { out->valid = false; break; }
        out->items[out->size++] = {key.offset, key.virtualTag, key.virtualInt,
                key.permutation, child.offset, child.permutation, key.virtualString};
        previous = key;
        havePrevious = true;
    }
#if CURSOR_COUNTS
    out->counts = counts;
#endif
}
}
