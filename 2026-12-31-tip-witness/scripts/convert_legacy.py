"""Re-save pre-1.6 PyTorch checkpoints in the zip format with an allow-list unpickler (no code execution)."""
import sys, pickle, collections, struct
import numpy as np, torch

OK = {('collections', 'OrderedDict'): collections.OrderedDict,
      ('torch._utils', '_rebuild_tensor_v2'): lambda st, off, size, stride, *a: ('T', st, off, size, stride),
      ('torch', 'FloatStorage'): 'f4', ('torch', 'LongStorage'): 'i8', ('torch', 'IntStorage'): 'i4'}


class U(pickle.Unpickler):
    def find_class(self, m, n):
        if (m, n) in OK: return OK[(m, n)]
        raise pickle.UnpicklingError(f'blocked {m}.{n}')
    def persistent_load(self, pid): return ('S', pid[1], pid[2])


def convert(path):
    with open(path, 'rb') as f:
        if f.read(2) == b'PK': return 'already zip'
        f.seek(0); [U(f).load() for _ in range(3)]; obj = U(f).load(); keys = U(f).load(); st = {}
        dt = {}
        def walk(o):
            if isinstance(o, tuple) and o and o[0] == 'T': dt[o[1][2]] = o[1][1]
            elif isinstance(o, dict): [walk(v) for v in o.values()]
        walk(obj)
        for k in keys:
            n = struct.unpack('<q', f.read(8))[0]; d = np.dtype(dt[k]); st[k] = torch.from_numpy(np.frombuffer(f.read(n * d.itemsize), d).copy())
        def build(o):
            if isinstance(o, tuple) and o and o[0] == 'T':
                return torch.as_strided(st[o[1][2]], o[3], o[4], o[2]).clone() if len(o[3]) else st[o[1][2]][o[2]].clone()
            return collections.OrderedDict((k, build(v)) for k, v in o.items()) if isinstance(o, dict) else o
        new = build(obj)
    torch.save(new, path); return 'converted'


if __name__ == '__main__':
    for p in sys.argv[1:]: print(p, convert(p))
