"""Load a pickle while only allowing plain containers and numpy arrays (no arbitrary code)."""
import pickle, sys, io
ALLOW = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"), ("numpy", "ndarray"), ("numpy", "dtype"),
         ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"), ("collections", "OrderedDict"), ("builtins", "set"), ("builtins", "tuple")}
class R(pickle.Unpickler):
    def find_class(self, m, n):
        if (m, n) in ALLOW:
            return super().find_class(m, n)
        raise pickle.UnpicklingError(f"blocked {m}.{n}")
def load(p):
    return R(open(p, "rb")).load()
if __name__ == "__main__":
    for f in sys.argv[1:]:
        try:
            d = load(f)
        except Exception as e:
            print("==", f, "ERR", e); continue
        print("==", f, type(d).__name__, len(d))
        if isinstance(d, dict):
            for k in list(d)[:2]:
                s = repr(d[k]); print(" ", repr(k), s[:700])
        else:
            print(" ", repr(d)[:500])
