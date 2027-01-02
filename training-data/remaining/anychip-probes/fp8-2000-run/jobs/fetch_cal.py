import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
import json
OUT = os.path.expanduser('~/fp8-2000-run-out')
R1 = json.load(open(f'{OUT}/calib_pc1.json'))
for k in ('1041','1042','1043','1046','1049','1050','1051','1052','1053','1054','1058','1059','1060','1061','1062','1063','1068','1069','1070','1075','1076','1077','1079','1081','1082','1083'):
    print(k, json.dumps(R1.get(k), default=float)[:330], flush=True)
R2 = json.load(open(f'{OUT}/calib_pc2.json'))
for k in ('1074','1080'):
    print(k, json.dumps(R2.get(k), default=float)[:400], flush=True)
