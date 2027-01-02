#!/usr/bin/env python3
"""Assemble statebench.cpp = fp8bench.cpp + session-7 STATE modes (.inc)."""
import os
BASE = os.path.expanduser('~/workspace/anychip-probes/fp8-2000-run')
src = open(os.path.expanduser('~/workspace/anychip-probes/fp8-hammer/harness/fp8bench.cpp')).read()
inc = open(f'{BASE}/jobs/statebench_modes.inc').read()

marker = '// ---------------- dispatch ----------------'
assert marker in src
src = src.replace(marker, inc + '\n' + marker, 1)

dispatch_add = '''
 if(mode=="heur"){ if(!parseCommon(a.data(),n,dt,lay,M,N,K)) return 2;
   uint64_t wsMB = n>5?(uint64_t)atol(a[5]):32; return execHeur(dt,lay,M,N,K,wsMB); }
 if(mode=="batchws"){ if(!parseCommon(a.data(),n,dt,lay,M,N,K)) return 2;
   long B = n>5?atol(a[5]):1; uint64_t wsMB = n>6?(uint64_t)atol(a[6]):32; return execBatchws(dt,lay,M,N,K,B,wsMB); }
 if(mode=="wsmin"){ if(!parseCommon(a.data(),n,dt,lay,M,N,K)) return 2; return execWsmin(dt,lay,M,N,K); }
 if(mode=="wsdirty"){ if(!parseCommon(a.data(),n,dt,lay,M,N,K)) return 2;
   std::string arm = n>5?a[5]:"nan"; return execWsdirty(dt,lay,M,N,K,arm); }
 if(mode=="wscanary"){ if(!parseCommon(a.data(),n,dt,lay,M,N,K)) return 2; return execWscanary(dt,lay,M,N,K); }
 if(mode=="wsstreams"){ if(!parseCommon(a.data(),n,dt,lay,M,N,K)) return 2;
   std::string m = n>5?a[5]:"shared"; return execWsstreams(dt,lay,M,N,K,m); }
 if(mode=="wsstreamsmix"){ if(!parseCommon(a.data(),n,dt,lay,M,N,K)) return 2; return execWsstreamsmix(dt,lay,M,N,K); }
 if(mode=="handles"){ if(!parseCommon(a.data(),n,dt,lay,M,N,K)) return 2; return execHandles(dt,lay,M,N,K); }
 if(mode=="reset"){ if(!parseCommon(a.data(),n,dt,lay,M,N,K)) return 2; return execReset(dt,lay,M,N,K); }
 if(mode=="capture"){ if(!parseCommon(a.data(),n,dt,lay,M,N,K)) return 2;
   std::string cm = n>5?a[5]:"global"; uint64_t wsMB = n>6?(uint64_t)atol(a[6]):32; return execCapture(dt,lay,M,N,K,cm,wsMB); }
 if(mode=="gnode"){ if(!parseCommon(a.data(),n,dt,lay,M,N,K)) return 2; return execGnode(dt,lay,M,N,K); }
 if(mode=="wsplace"){ if(!parseCommon(a.data(),n,dt,lay,M,N,K)) return 2;
   std::string o = n>5?a[5]:"wsfirst"; return execWsplace(dt,lay,M,N,K,o); }
 if(mode=="firstpick"){ if(!parseCommon(a.data(),n,dt,lay,M,N,K)) return 2; return execFirstpick(dt,lay,M,N,K); }
'''
anchor = ' if(mode=="degen")'
assert anchor in src
src = src.replace(anchor, dispatch_add + anchor, 1)

out = f'{BASE}/jobs/statebench.cpp'
open(out, 'w').write(src)
print('wrote', out, len(src), 'bytes')
