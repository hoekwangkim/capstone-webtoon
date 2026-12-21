# onnx 패키지 없이 ONNX 파일의 initializer(가중치)를 읽는다. protobuf wire format을 직접 푼다.
# ModelProto.graph=7, GraphProto.initializer=5, GraphProto.node=1
# TensorProto: dims=1, data_type=2, float_data=4, name=8, raw_data=9
import numpy as np

DT = {1: np.float32, 10: np.float16, 11: np.float64, 7: np.int64, 6: np.int32}


def _varint(b, i):
    r = s = 0
    while True:
        c = b[i]; i += 1
        r |= (c & 0x7F) << s; s += 7
        if c < 0x80:
            return r, i


def _fields(b):
    i = 0
    while i < len(b):
        k, i = _varint(b, i)
        f, w = k >> 3, k & 7
        if w == 0:
            v, i = _varint(b, i)
        elif w == 1:
            v = b[i:i + 8]; i += 8
        elif w == 5:
            v = b[i:i + 4]; i += 4
        elif w == 2:
            n, i = _varint(b, i); v = b[i:i + n]; i += n
        else:
            raise ValueError(w)
        yield f, w, v


def _tensor(b):
    dims, dt, name, raw, fl = [], 1, "", None, []
    for f, w, v in _fields(b):
        if f == 1:
            if w == 2:  # packed
                j = 0
                while j < len(v):
                    x, j = _varint(v, j); dims.append(x)
            else:
                dims.append(v)
        elif f == 2: dt = v
        elif f == 8: name = bytes(v).decode()
        elif f == 9: raw = bytes(v)
        elif f == 4 and w == 2: fl.append(bytes(v))
    if dt not in DT:
        return name, None
    if raw is not None:
        a = np.frombuffer(raw, DT[dt])
    elif fl:
        a = np.frombuffer(b"".join(fl), np.float32)
    else:
        return name, None
    return name, a.reshape(dims) if dims else a


def _node(b):
    ins, outs, op, name = [], [], "", ""
    for f, w, v in _fields(b):
        if f == 1: ins.append(bytes(v).decode())
        elif f == 2: outs.append(bytes(v).decode())
        elif f == 3: name = bytes(v).decode()
        elif f == 4: op = bytes(v).decode()
    return op, ins, outs, name


def load(path):
    b = memoryview(open(path, "rb").read())
    graph = next(v for f, w, v in _fields(b) if f == 7)
    inits, nodes = {}, []
    for f, w, v in _fields(graph):
        if f == 5:
            n, a = _tensor(v)
            if a is not None:
                inits[n] = a
        elif f == 1:
            nodes.append(_node(v))
    return inits, nodes
