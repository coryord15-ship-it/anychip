import os, sys
try:
    import transformers  # noqa
except ImportError:
    _vp = os.path.expanduser('~/torch211-venv/bin/python')
    if os.path.abspath(sys.executable) != os.path.abspath(_vp):
        os.execv(_vp, [_vp, os.path.abspath(__file__)])
