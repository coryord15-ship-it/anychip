#!/usr/bin/env python3
import os, subprocess
print(subprocess.run(['bash', '-c', "find /opt -name 'hipblasLt*.h' 2>/dev/null | head; echo ---; ls /opt/rocm/lib/hipblaslt/ 2>/dev/null | head; echo ---; ls -d /opt/rocm*/ 2>/dev/null; echo ---; find / -maxdepth 6 -name 'hipblasLt.h' 2>/dev/null | head"], capture_output=True, text=True).stdout, flush=True)
print('RECON23 DONE', flush=True)
