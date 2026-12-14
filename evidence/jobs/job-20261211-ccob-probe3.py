import subprocess, sys, os
sys.path.insert(0, os.path.expanduser("~/tools/isa-diff"))
import ccob_extract as ccob
A = "/opt/rocm-7.2.4/lib/hipblaslt/library/TensileLibrary_HH_HH_HA_UA_Type_HH_HPA_Contraction_l_Ailk_Bljk_Cijk_Dijk_gfx1201.co"
hdr, entries = ccob.extract_file(A)
print("HDR", hdr, flush=True)
for e in entries:
    d = e["data"]
    print("ENTRY", e["id"], e["size"], "head", d[:32].hex(), flush=True)
    if d:
        open("/tmp/entry.bin", "wb").write(d)
        for cmd in [["/opt/rocm/llvm/bin/llvm-objdump", "-d", "/tmp/entry.bin"],
                    ["/opt/rocm/llvm/bin/llvm-objdump", "--offloading", "-d", "/tmp/entry.bin"],
                    ["file", "/tmp/entry.bin"]]:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            print("CMD", cmd[1:], "RC", p.returncode, flush=True)
            print("OUT", (p.stdout or "")[:600], flush=True)
            print("ERR", (p.stderr or "")[:300], flush=True)
print("DONE_PROBE3", flush=True)
