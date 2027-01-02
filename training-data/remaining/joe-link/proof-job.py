import platform, sys
print("HELLO FROM CORYS PC via Joe Link", flush=True)
print("python:", sys.version.split()[0], "| platform:", platform.system(), platform.release(), flush=True)
try:
    import torch
    print("torch here:", torch.__version__, flush=True)
except Exception as e:
    print("torch in this interpreter: NO -", type(e).__name__, flush=True)
print("proof job done", flush=True)
