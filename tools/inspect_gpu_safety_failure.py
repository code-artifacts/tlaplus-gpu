"""Inspect a safety failure arena without loading CUDA or changing visited."""
import argparse
import json
import mmap
import struct
from pathlib import Path

HEADER = struct.Struct("<QIIQQQQ")
RECORD_V1 = struct.Struct("<12i320q")
RECORD = struct.Struct("<12i448q")


def inspect(path):
    with Path(path).open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
        if len(data) < HEADER.size:
            raise ValueError("truncated failure header")
        magic, version, record_bytes, words, program_words, expressions, source_base = HEADER.unpack_from(data)
        layout = RECORD_V1 if version == 1 else RECORD
        if magic != 0x544C435341464531 or version not in (1, 2) or record_bytes != layout.size:
            raise ValueError("unsupported safety failure format")
        if len(data) != HEADER.size + layout.size + 8 * (words + program_words + 2 * expressions):
            raise ValueError("truncated or inconsistent failure payload")
        record = layout.unpack_from(data, HEADER.size)
        keys = ("claim", "source", "branch", "operation", "expression", "ir_status", "phase",
                "domain", "choice", "vars", "locals", "entry_heap_top")
        result = dict(zip(keys, record[:12]))
        names = ("OK", "STACK_OVERFLOW", "STACK_UNDERFLOW", "TYPE_ERROR", "BAD_OPCODE", "APPLY_FAILED",
                 "NO_RETURN", "HEAP_OVERFLOW", "CHOOSE_FAILED", "ARITHMETIC_ERROR", "CAPACITY_EXCEEDED")
        result["ir_status_name"] = names[result["ir_status"]] if 0 <= result["ir_status"] < len(names) else "UNCLASSIFIED"
        if result["claim"] != 1 or not 0 <= result["vars"] <= 128 or not 0 <= result["locals"] <= 64:
            raise ValueError("unpublished or invalid failure record")
        result["source"] += source_base
        result.update(current_roots=list(record[12:12 + result["vars"]]),
                      next_roots=list(record[140:140 + result["vars"]]),
                      enum_bindings=list(record[268:268 + result["locals"]]), heap_words=words)
        result["source_roots"] = list(record[332:332 + result["vars"]]) if version == 2 else result["current_roots"]
        expression = result["expression"]
        if 0 <= expression < expressions:
            program_start = HEADER.size + layout.size + 8 * words
            starts = program_start + 8 * program_words
            first = struct.unpack_from("<q", data, starts + 8 * expression)[0]
            length = struct.unpack_from("<q", data, starts + 8 * expressions + 8 * expression)[0]
            if first < 0 or length < 0 or first + length > program_words or length % 2:
                raise ValueError("invalid expression bounds")
            code = struct.unpack_from("<" + "q" * length, data, program_start + first * 8)
            result["ir"] = [list(code[i:i + 2]) for i in range(0, length, 2)]
        # Offsets identify shared immutable objects. Keep the DAG instead of
        # expanding it exponentially; scalar model/string IDs need the model map.
        pending = [v for v in result["source_roots"] if v >= 0]
        values = {}
        heap_start = HEADER.size + layout.size
        while pending:
            offset = pending.pop()
            if offset in values:
                continue
            if offset >= words:
                raise ValueError("source root outside saved arena")
            header = struct.unpack_from("<Q", data, heap_start + offset * 8)[0]
            tag, arity, aux = header & 255, (header >> 8) & 0xFFFFFF, header >> 32
            size = 1 if tag in (0, 1, 2) else 2 if tag in (9, 255, 13) else 3 if tag in (3, 8, 10) else 1 + arity if tag in (4, 5, 12) else 3 + arity if tag == 6 and aux == 1 else 1 + 2 * arity
            if offset + size > words or tag not in range(14) and tag != 255:
                raise ValueError("invalid encoded source object")
            payload = list(struct.unpack_from("<" + "q" * (size - 1), data, heap_start + (offset + 1) * 8))
            values[offset] = {"tag": tag, "arity": arity, "aux": aux, "payload": payload}
            if tag in (4, 5, 10, 12, 13):
                pending.extend(payload)
            elif tag == 6:
                pending.extend(payload[2:] if aux == 1 else payload)
            elif tag in (7, 11):
                pending.extend(payload[arity:])
        result["source_objects"] = values
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    args = parser.parse_args()
    print(json.dumps(inspect(args.artifact), indent=2))
