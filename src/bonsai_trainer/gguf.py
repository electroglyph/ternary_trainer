"""Little-endian GGUF v3 reader for the released Prism qwen35 tensor types."""

import math
import mmap
import struct
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np

F32 = 0
F16 = 1
Q4_0 = 2
Q2_K = 10
Q3_K = 11
TQ1_0 = 34
PTQ1_0 = 143
BLOCK = 128
BLOCK_BYTES = 28
_TYPES = {
    F32: (1, 4), F16: (1, 2), Q4_0: (32, 18), Q2_K: (256, 84), Q3_K: (256, 110),
    PTQ1_0: (BLOCK, BLOCK_BYTES), TQ1_0: (256, 54),
}
_SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f",
            7: "?", 10: "Q", 11: "q", 12: "d"}


@dataclass(frozen=True)
class Tensor:
    name: str
    dims: tuple[int, ...]
    kind: int
    offset: int
    nbytes: int

    @property
    def shape(self):
        return self.dims[::-1]


class GGUF:
    def __init__(self, path):
        self.path = Path(path).resolve(strict=True)
        self._digest = None
        with self.path.open("rb") as stream:
            self.data = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            self._parse()
        except BaseException:
            self.data.close()
            raise

    def _parse(self):
        data = self.data
        cursor = 0

        def read(fmt):
            nonlocal cursor
            fmt = "<" + fmt
            size = struct.calcsize(fmt)
            if cursor + size > len(data):
                raise ValueError("Truncated GGUF header")
            result = struct.unpack_from(fmt, data, cursor)
            cursor += size
            return result[0] if len(result) == 1 else result

        def string():
            nonlocal cursor
            size = read("Q")
            if size > len(data) - cursor:
                raise ValueError("Truncated GGUF string")
            start, cursor = cursor, cursor + size
            return data[start:cursor].decode("utf-8")

        def value(kind):
            if kind == 8:
                return string()
            if kind == 9:
                subtype, count = read("IQ")
                if subtype == 9 or count > len(data) - cursor:
                    raise ValueError("Invalid GGUF metadata array")
                return [value(subtype) for _ in range(count)]
            if kind not in _SCALARS:
                raise ValueError(f"Unknown GGUF metadata type {kind}")
            return read(_SCALARS[kind])

        if read("4sI") != (b"GGUF", 3):
            raise ValueError("Expected a little-endian GGUF v3 file")
        tensors, fields = read("QQ")
        if max(tensors, fields) > len(data):
            raise ValueError("Invalid GGUF header counts")
        self.meta = {}
        for _ in range(fields):
            key = string()
            if key in self.meta:
                raise ValueError(f"Duplicate GGUF field {key}")
            self.meta[key] = value(read("I"))
        alignment = self.meta.get("general.alignment", 32)
        if type(alignment) is not int or alignment <= 0 or alignment & (alignment - 1):
            raise ValueError("Invalid GGUF alignment")
        descriptors = {}
        for _ in range(tensors):
            name = string()
            rank = read("I")
            if rank not in range(1, 5) or name in descriptors:
                raise ValueError(f"Invalid GGUF tensor descriptor {name}")
            dims = tuple(read("Q") for _ in range(rank))
            kind, offset = read("IQ")
            if kind not in _TYPES or any(d == 0 for d in dims) or offset % alignment:
                raise ValueError(f"Unsupported tensor type, dimensions or alignment for {name}")
            group, size = _TYPES[kind]
            if dims[0] % group:
                raise ValueError(f"Incomplete quantization group in {name}")
            descriptors[name] = (dims, kind, offset, math.prod(dims) // group * size)
        start = (cursor + alignment - 1) & -alignment
        self.tensors = {
            name: Tensor(name, dims, kind, start + offset, size)
            for name, (dims, kind, offset, size) in descriptors.items()
        }
        end = start
        for tensor in sorted(self.tensors.values(), key=lambda t: t.offset):
            if tensor.offset < end or tensor.offset + tensor.nbytes > len(data):
                raise ValueError(f"Overlapping or truncated GGUF tensor {tensor.name}")
            end = tensor.offset + tensor.nbytes

    def digest(self):
        if self._digest is None:
            self._digest = sha256(self.data).hexdigest()
        return self._digest

    def f32(self, tensor):
        if tensor.kind == F16:
            return np.ndarray(tensor.shape, "<f2", self.data, tensor.offset).astype(np.float32)
        if tensor.kind != F32:
            raise TypeError(tensor.name)
        return np.ndarray(tensor.shape, "<f4", self.data, tensor.offset)

    def blocks(self, tensor):
        if tensor.kind not in (PTQ1_0, TQ1_0, Q2_K, Q3_K):
            raise TypeError(tensor.name)
        rows, width = tensor.shape
        group, size = _TYPES[tensor.kind]
        return np.ndarray((rows, width // group, size), np.uint8, self.data, tensor.offset)
