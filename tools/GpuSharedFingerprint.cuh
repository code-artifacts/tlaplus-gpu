// Experimental shared traversal. Both byte streams match the existing helpers.
struct GpuSemanticFingerprintPair {
    unsigned long long fp, digest;
    __device__ void byte(unsigned int value) {
        fp = semanticFpByte(fp, value);
        digest = semanticFpByte(digest, value, true);
    }
    __device__ void integer(int value) {
        unsigned int x = (unsigned int) value;
        for (int i = 0; i < 4; i++, x >>= 8) byte(x);
    }
    __device__ bool string(unsigned long long id) {
        const int index = semanticStringIndex(id);
        if (index < 0) return false;
        const int start = dSemanticStringOffsets[index];
        const int limit = dSemanticStringOffsets[index + 1];
        byte(3U);
        integer(limit - start);
        for (int i = start; i < limit; i++) {
            const unsigned int character = dSemanticStringChars[i];
            byte(character);
            digest = semanticFpByte(digest, character >> 8, true);
        }
        return true;
    }
};

__device__ bool semanticValueFingerprintPair(const GpuSemanticRef& value,
        GpuSemanticFingerprintPair* pair, int depth) {
    if (depth > 128) return false;
    switch (semanticTag(value)) {
    case GPU_TLA_TAG_BOOL:
        pair->byte(0U);
        pair->byte(gpuTlaAux(value.heap[value.offset]) != 0 ? 't' : 'f');
        return true;
    case GPU_TLA_TAG_INT:
        pair->byte(1U);
        pair->integer(semanticIntValue(value));
        return true;
    case GPU_TLA_TAG_STRING:
        return pair->string(semanticStringId(value));
    case GPU_TLA_TAG_MODEL: {
        int index = 0, type = 0, token = 0;
        unsigned long long id = 0;
        if (!semanticModel(value, &index, &type, &id, &token)) return false;
        pair->fp = semanticFpInt(semanticFpByte(pair->fp, 21U), token);
        pair->digest = semanticFpByte(pair->digest, 21U, true);
        return semanticFpString(pair->digest, id, &pair->digest, true);
    }
    case GPU_TLA_TAG_SET_ENUM:
    case GPU_TLA_TAG_INTERVAL: {
        int size = 0;
        if (!semanticSetCardinality(value, depth + 1, &size)) return false;
        pair->byte(5U);
        pair->integer(size);
        bool havePrevious = false;
        GpuSemanticRef previous = semanticIntRef(0);
        for (int i = 0; i < size; i++) {
            GpuSemanticRef next;
            if (!semanticSetNext(value, havePrevious, previous, depth + 1, &next)
                    || !semanticValueFingerprintPair(next, pair, depth + 1)) return false;
            previous = next;
            havePrevious = true;
        }
        return true;
    }
    case GPU_TLA_TAG_TUPLE:
    case GPU_TLA_TAG_FCN_RCD: {
        const int size = semanticArity(value);
        pair->byte(9U);
        pair->integer(size);
        for (int i = 0; i < size; i++) {
            GpuSemanticRef domain, child;
            if (!semanticFunctionPair(value, i, depth + 1, &domain, &child)
                    || !semanticValueFingerprintPair(domain, pair, depth + 1)
                    || !semanticValueFingerprintPair(child, pair, depth + 1)) return false;
        }
        return true;
    }
    case GPU_TLA_TAG_RECORD: {
        const int size = semanticArity(value);
        pair->byte(9U);
        pair->integer(size);
        for (int i = 0; i < size; i++) {
            GpuSemanticRef name, child;
            if (!semanticRecordPair(value, i, &name, &child)
                    || !semanticValueFingerprintPair(name, pair, depth + 1)
                    || !semanticValueFingerprintPair(child, pair, depth + 1)) return false;
        }
        return true;
    }
    default:
        return false;
    }
}
