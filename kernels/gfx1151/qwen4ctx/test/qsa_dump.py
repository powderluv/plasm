"""qsa_dump.py - read the dump files that the QSA GPU tests write (see qsa_gpu.h dump_sec)."""
import struct


def read(path):
    d = open(path, "rb").read()
    o = 0
    out = {}
    while o < len(d):
        n, = struct.unpack_from("<I", d, o)
        o += 4
        name = d[o:o + n].decode()
        o += n
        b, = struct.unpack_from("<Q", d, o)
        o += 8
        out[name] = d[o:o + b]
        o += b
    return out


def f32s(b):
    return list(struct.unpack("<%df" % (len(b) // 4), b))


def u32s(b):
    return list(struct.unpack("<%dI" % (len(b) // 4), b))


def u16s(b):
    return list(struct.unpack("<%dH" % (len(b) // 2), b))


def u32(b):
    return struct.unpack("<I", b)[0]
