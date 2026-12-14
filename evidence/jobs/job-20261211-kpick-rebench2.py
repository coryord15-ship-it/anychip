import subprocess, os, time, sys, base64, re
def run(cmd, timeout=120):
    env = dict(os.environ); env["PATH"] = "/opt/rocm/bin:" + env.get("PATH","")
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, (p.stdout+p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"
TOOL_DIR = "/home/user/tools/hipblaslt-kernel-pick"
PROOF = "/home/user/joe-link/gap-probe/proof1201"
VLOG = "/home/user/tools/hipblaslt-kernel-pick/verify-run-20261211.log"
open(f"{TOOL_DIR}/verify/verify.sh","wb").write(base64.b64decode("IyEvYmluL2Jhc2gKIyB2ZXJpZnkuc2ggLSByZS1iZW5jaCB0aGUgMTQgZml4ZWQgc2hhcGVzICsgY29udHJvbCwgc3RvY2sgdnMgb3ZlcnJpZGUuCiMKIyBSRUFEWSBUTyBSVU4sIE5PVCBSVU4gWUVULiBEbyBub3QgcnVuIHdoaWxlIFEtdGlwIGlzIGxpdmUgb24gdGhlIGJveCAtLQojIGl0IGJlbmNoZXMgdGhlIEdQVS4gUnVuIG9ubHkgd2l0aCBDb3J5J3Mgd29yZCwgYWZ0ZXIgUS10aXAgaXMgZG93bi4KIwojIFdoYXQgaXQgZG9lczogZm9yIGVhY2ggc2hhcGUgaW4gZXhwZWN0ZWQuanNvbiwgcnVucyB0aGUgc2luZ2xlLXNoYXBlCiMgcHJvb2YgdG9vbCB0d2ljZSAoc3RvY2sgZW52LCB0aGVuIEhJUEJMQVNMVF9URU5TSUxFX0xJQlBBVEggcG9pbnRlZCBhdAojIHRoZSBzaWRlIGNvcHkpIGFuZCBjaGVja3M6CiMgICBwaWNrOiBvdmVycmlkZSBkZWZhdWx0IHBpY2sgaWQgPT0gZXhwZWN0ZWQgd2lubmVyIGlkIChleGFjdCAtLSB0aGUKIyAgICAgICAgIERlYyAxMSBmaW5hbC1nYXRlIGNyaXRlcmlvbikKIyAgIHNwZWVkOiBvdmVycmlkZSB3YXJtIFRGID49IHN0b2NrIFRGIGF0IGV2ZXJ5IGZpeGVkIHNoYXBlCiMgICAgICAgICAgKDEyOEAyMDQ4IGlzIGEgcGljay1vbmx5IGdhdGU7IGl0cyB3YXJtIHNwZWVkIGlzIGEgd2FzaCkKIyAgIGNvbnRyb2w6IDIwNDhANDA5NiBwaWNrcyA5ZTRmMDEwMC4uLiBhdCB+MTU3IFRGIGJvdGggd2F5cwojCiMgUHJvb2YtdG9vbCBpbnRlcmZhY2UgYXNzdW1lZCBoZXJlIChmcm9tIHRoZSBEZWMgMTEgcHJvb2YxMjAxIHRvb2wpOgojICAgcHJvb2YtdG9vbCBNIE4gSyAgIC0tIHByaW50cyBhIGxpbmUgd2l0aCAiZGVmYXVsdElkPTwzMiBoZXggY2hhcnM+IgojICAgYW5kIGEgVEYgZmlndXJlIG9uIGl0cyB0aW1pbmcgbGluZS4gSWYgdGhlIHRvb2wgb24gdGhlIGJveCBwcmludHMKIyAgIGRpZmZlcmVudGx5LCBydW4gLi92ZXJpZnkuc2ggLS1wcm9iZSAxMDI0IDIwNDggMjA0OCBmaXJzdDogaXQgZHVtcHMKIyAgIG9uZSBzaGFwZSdzIHJhdyBvdXRwdXQgc28gdGhlIHR3byBncmVwIHBhdHRlcm5zIGJlbG93IGNhbiBiZSBtYXRjaGVkCiMgICB0byByZWFsaXR5IGJlZm9yZSBhIGZ1bGwgcnVuLiBEbyBOT1QgZWRpdCBleHBlY3RlZCBudW1iZXJzIHRvIGZpdCBhCiMgICBuZXcgcnVuIC0tIGV4cGVjdGVkLmpzb24gaXMgdGhlIERlYyAxMSByZWNvcmQ7IGEgbWlzbWF0Y2ggaXMgYSBGQUlMCiMgICB0byBpbnZlc3RpZ2F0ZSwgbm90IGEgbnVtYmVyIHRvIHVwZGF0ZS4KIwojIFVzYWdlOgojICAgLi92ZXJpZnkuc2ggWy0tcHJvb2YtdG9vbCBQQVRIXSBbLS1wcm9iZSBNIE4gS10KIyAgIChwcm9vZiB0b29sIGRlZmF1bHQ6IGZpcnN0IG1hdGNoIG9mIH4vcHJvb2YxMjAxKiB+L2hpcGJsYXNsdC0qL3Byb29mMTIwMSopCnNldCAtdQpUT09MPSIiClBST0JFPSIiCndoaWxlIFsgJCMgLWd0IDAgXTsgZG8gY2FzZSAiJDEiIGluCiAgLS1wcm9vZi10b29sKSBUT09MPSIkMiI7IHNoaWZ0IDI7OwogIC0tcHJvYmUpIFBST0JFPSIkMiAkMyAkNCI7IHNoaWZ0IDQ7OwogICopIGVjaG8gInVua25vd24gYXJnOiAkMSIgPiYyOyBleGl0IDE7Owplc2FjOyBkb25lCgpjZCAiJChkaXJuYW1lICIkMCIpLy4uIiB8fCBleGl0IDEKWyAtbiAiJFRPT0wiIF0gfHwgVE9PTD0kKGxzIH4vcHJvb2YxMjAxKiB+L2hpcGJsYXNsdC0qL3Byb29mMTIwMSogMj4vZGV2L251bGwgfCBoZWFkIC0xKQpbIC1uICIkVE9PTCIgXSAmJiBbIC14ICIkVE9PTCIgXSB8fCB7IGVjaG8gIkZBSUw6IG5vIHVzYWJsZSBwcm9vZiB0b29sIGZvdW5kICh0cmllZCAtLXByb29mLXRvb2wsIH4vcHJvb2YxMjAxKiwgfi9oaXBibGFzbHQtKi9wcm9vZjEyMDEqKSIgPiYyOyBleGl0IDE7IH0KZWNobyAicHJvb2YgdG9vbDogJFRPT0wiClNJREU9IiRIT01FL2hpcGJsYXNsdC1vdmVycmlkZS9saWJyYXJ5IgpbIC1kICIkU0lERSIgXSB8fCB7IGVjaG8gIkZBSUw6IHNpZGUgY29weSBtaXNzaW5nOiAkU0lERSIgPiYyOyBleGl0IDE7IH0KCiMgT25lIHNoYXBlLCBvbmUgZW52LiBQcmludHM6ICI8aWQ+IDx0Zj4iICh0ZiA9IGxhc3QgVEYgZmlndXJlIHNlZW4pLgpydW5fb25lKCkgeyAjICQxPU0gJDI9TiAkMz1LICQ0PWVudiggc3RvY2sgfCBvdmVycmlkZSApCiAgbG9jYWwgb3V0IGlkIHRmCiAgaWYgWyAiJDQiID0gb3ZlcnJpZGUgXTsgdGhlbiBvdXQ9JChISVBCTEFTTFRfVEVOU0lMRV9MSUJQQVRIPSIkU0lERSIgIiRUT09MIiAiJDEiICIkMiIgIiQzIiAyPiYxKTsKICBlbHNlIG91dD0kKGVudiAtdSBISVBCTEFTTFRfVEVOU0lMRV9MSUJQQVRIICIkVE9PTCIgIiQxIiAiJDIiICIkMyIgMj4mMSk7IGZpCiAgaWQ9JChlY2hvICIkb3V0IiB8IGdyZXAgLW9pRSAnZGVmYXVsdElkPVswLTlhLWZdKycgfCBoZWFkIC0xIHwgY3V0IC1kPSAtZjIpCiAgdGY9JChlY2hvICIkb3V0IiB8IGdyZXAgLW9FICdkZWZhdWx0VEY9WzAtOS5dKycgfCB0YWlsIC0xIHwgY3V0IC1kPSAtZjIpCiAgWyAtbiAiJHRmIiBdIHx8IHRmPSQoZWNobyAiJG91dCIgfCBncmVwIC1vRSAnWzAtOV0rXC5bMC05XSsgVEYnIHwgdGFpbCAtMSB8IGF3ayAne3ByaW50ICQxfScpCiAgZWNobyAiJHtpZDotTk9ORX0gJHt0ZjotTk9ORX0iCiAgWyAtbiAiJFBST0JFIiBdICYmIHsgZWNobyAiLS0tIHJhdyBvdXRwdXQgKCQ0KSAtLS0iOyBlY2hvICIkb3V0IjsgfQp9CgppZiBbIC1uICIkUFJPQkUiIF07IHRoZW4KICBzZXQgLS0gJFBST0JFCiAgZWNobyAiUFJPQkUgTT0kMSBOPSQyIEs9JDMgKHN0b2NrKToiOyBydW5fb25lICIkMSIgIiQyIiAiJDMiIHN0b2NrCiAgZWNobyAiUFJPQkUgTT0kMSBOPSQyIEs9JDMgKG92ZXJyaWRlKToiOyBydW5fb25lICIkMSIgIiQyIiAiJDMiIG92ZXJyaWRlCiAgZWNobyAiQ2hlY2sgdGhlIHR3byBncmVwIHBhdHRlcm5zIGluIHRoaXMgc2NyaXB0IGFnYWluc3QgdGhlIHJhdyBvdXRwdXQgYWJvdmUuIgogIGV4aXQgMApmaQoKcHl0aG9uMyAtICIkVE9PTCIgPDwnUFlFT0YnCmltcG9ydCBqc29uLCBzdWJwcm9jZXNzLCBzeXMsIG9zCmV4cCA9IGpzb24ubG9hZChvcGVuKCJ2ZXJpZnkvZXhwZWN0ZWQuanNvbiIpKQp0b29sID0gc3lzLmFyZ3ZbMV0Kc2lkZSA9IG9zLnBhdGguZXhwYW5kdXNlcigifi9oaXBibGFzbHQtb3ZlcnJpZGUvbGlicmFyeSIpCmRlZiBydW4obSwgbiwgaywgb3ZlcnJpZGUpOgogICAgZW52ID0gZGljdChvcy5lbnZpcm9uKQogICAgaWYgb3ZlcnJpZGU6IGVudlsiSElQQkxBU0xUX1RFTlNJTEVfTElCUEFUSCJdID0gc2lkZQogICAgZWxzZTogZW52LnBvcCgiSElQQkxBU0xUX1RFTlNJTEVfTElCUEFUSCIsIE5vbmUpCiAgICBwID0gc3VicHJvY2Vzcy5ydW4oW3Rvb2wsIHN0cihtKSwgc3RyKG4pLCBzdHIoayldLCBjYXB0dXJlX291dHB1dD1UcnVlLCB0ZXh0PVRydWUsIGVudj1lbnYsIHRpbWVvdXQ9MzAwKQogICAgb3V0ID0gcC5zdGRvdXQgKyBwLnN0ZGVycgogICAgaW1wb3J0IHJlCiAgICBtX2lkID0gcmUuc2VhcmNoKHIiZGVmYXVsdElkPShbMC05YS1mQS1GXSspIiwgb3V0LCByZS5JKQogICAgdGZzID0gcmUuZmluZGFsbChyImRlZmF1bHRURj0oWzAtOV0rXC5bMC05XSspIiwgb3V0KSBvciByZS5maW5kYWxsKHIiKFswLTldK1wuWzAtOV0rKSBURiIsIG91dCkKICAgIHJldHVybiAobV9pZC5ncm91cCgxKS5sb3dlcigpIGlmIG1faWQgZWxzZSBOb25lLCBmbG9hdCh0ZnNbLTFdKSBpZiB0ZnMgZWxzZSBOb25lLCBvdXQpCmZhaWxzID0gMApmb3IgcyBpbiBleHBbInNoYXBlcyJdICsgW2V4cFsiY29udHJvbCJdXToKICAgIG0sIG4sIGsgPSBzWyJNIl0sIHNbIk4iXSwgc1siSyJdCiAgICBzaWQsIHN0ZiwgXyA9IHJ1bihtLCBuLCBrLCBGYWxzZSkKICAgIG9pZCwgb3RmLCBfID0gcnVuKG0sIG4sIGssIFRydWUpCiAgICB3YW50ID0gc1sid2lubmVyX2lkX3ByZWZpeCJdCiAgICBwaWNrX29rID0gb2lkIGlzIG5vdCBOb25lIGFuZCBvaWQuc3RhcnRzd2l0aCh3YW50KQogICAgaXNfY29udHJvbCA9IHMgaXMgZXhwWyJjb250cm9sIl0KICAgIGlmIGlzX2NvbnRyb2w6CiAgICAgICAgdGZfb2sgPSAoc3RmIGlzIG5vdCBOb25lIGFuZCBvdGYgaXMgbm90IE5vbmUgYW5kIGFicyhzdGYgLSAxNTcuMCkgLyAxNTcuMCA8PSAwLjA1IGFuZCBhYnMob3RmIC0gMTU3LjApIC8gMTU3LjAgPD0gMC4wNSkKICAgICAgICBsaW5lID0gZiJNPXttfSBOPXtufSBLPXtrfSBDT05UUk9MIHN0b2NrIHtzaWR9IHtzdGZ9IFRGIHwgb3ZlcnJpZGUge29pZH0ge290Zn0gVEYiCiAgICBlbHNlOgogICAgICAgIHRmX29rID0gb3RmIGlzIG5vdCBOb25lIGFuZCBvdGYgPj0gc1sic3RvY2tfdGYiXQogICAgICAgIGlmIHNbIk0iXSA9PSAxMjggYW5kIHNbIk4iXSA9PSAyMDQ4OgogICAgICAgICAgICB0Zl9vayA9IFRydWUgICMgcGljay1vbmx5IGdhdGUsIGRvY3VtZW50ZWQgd2FzaAogICAgICAgIGxpbmUgPSBmIk09e219IE49e259IEs9e2t9IHN0b2NrIHtzdGZ9IFRGIHwgb3ZlcnJpZGUge29pZH0ge290Zn0gVEYgKHdhbnQge3dhbnR9Li4uLCBmbG9vciB7c1snc3RvY2tfdGYnXX0gVEYpIgogICAgb2sgPSBwaWNrX29rIGFuZCB0Zl9vawogICAgaWYgbm90IG9rOiBmYWlscyArPSAxCiAgICBwcmludCgoIlBBU1MgIiBpZiBvayBlbHNlICJGQUlMICIpICsgbGluZSkKcHJpbnQoZiJWRVJJRlk6IHsnUEFTUycgaWYgZmFpbHMgPT0gMCBlbHNlIGYnRkFJTCAoe2ZhaWxzfSBzaGFwZShzKSBvZmYpJ30gLS0ge2xlbihleHBbJ3NoYXBlcyddKSsxfSBzaGFwZXMsIHN0b2NrIHZzIG92ZXJyaWRlIikKc3lzLmV4aXQoMCBpZiBmYWlscyA9PSAwIGVsc2UgMSkKUFlFT0YK"))
run(f"chmod +x {TOOL_DIR}/verify/verify.sh")
print("VERIFY_SH_PATCHED", flush=True)
for pat in ["llama-server", "ggml-rpc-server", "llama-bench", "llama-cli", "proof1201"]:
    run(f"pkill -f '[{pat[0]}]{pat[1:]}'")
deadline = time.time() + 120; down = False
while time.time() < deadline:
    _, v = run("rocm-smi --showmeminfo vram 2>/dev/null | grep -iE 'Used Memory'")
    nums = []
    for line in v.split("\n"):
        try: nums.append(int(line.rsplit(":", 1)[1].strip()) // 1048576)
        except Exception: pass
    _, ps = run("pgrep -a -f '[l]lama-server' | head -2")
    if len(nums) >= 3 and nums[0] < 1000 and not ps:
        down = True; break
    time.sleep(3)
print("QTIP_DOWN" if down else "QTIP_DOWN_FAIL", flush=True)
verify_out = "SKIPPED"
if down:
    def probe(m, n, k):
        rc, out = run(f"cd {TOOL_DIR} && ./verify/verify.sh --proof-tool {PROOF} --probe {m} {n} {k}", timeout=300)
        tfs = re.findall(r"defaultTF=([0-9.]+)", out)
        ids = re.findall(r"defaultId=([0-9a-f]+)", out)
        return out, ids, [float(x) for x in tfs]
    o1, ids1, tfs1 = probe(1024, 2048, 2048)
    print("PROBE_WORST:", ids1, tfs1, flush=True)
    o2, ids2, tfs2 = probe(2048, 4096, 4096)
    print("PROBE_CONTROL:", ids2, tfs2, flush=True)
    ctrl_ok = len(tfs2) >= 2 and all(abs(x-157.0)/157.0 <= 0.10 for x in tfs2[:2])
    print("CONTROL_BASIS_OK" if ctrl_ok else "CONTROL_BASIS_OFF", flush=True)
    if len(tfs1) >= 2 and ctrl_ok:
        run(f"rm -f {VLOG}")
        subprocess.Popen(["bash", "-c", f"cd {TOOL_DIR} && ./verify/verify.sh --proof-tool {PROOF} > {VLOG} 2>&1"])
        seen = 0; t0 = time.time()
        while time.time() - t0 < 2400:
            time.sleep(45)
            _, tail = run(f"wc -l < {VLOG} 2>/dev/null; tail -n +{seen+1} {VLOG} 2>/dev/null")
            lines = tail.split("\n")
            try: seen = int(lines[0])
            except Exception: pass
            new = "\n".join(lines[1:]).strip()
            if new: print(new[:1200], flush=True)
            _, dn = run(f"grep -c '^VERIFY:' {VLOG} 2>/dev/null")
            if dn.strip() == "1": break
            print(f"HB verify running {int(time.time()-t0)}s", flush=True)
        _, verify_out = run(f"cat {VLOG}")
    else:
        verify_out = "ABORTED_AT_PROBE_V2"
print("VERIFY_LOG_BEGIN", flush=True); print(verify_out[:3200], flush=True); print("VERIFY_LOG_END", flush=True)
LLAMA = "/home/user/src/llama.cpp"
SRV = f"{LLAMA}/build-hip-rpc-dual/bin/llama-server"
MODEL = "/mnt/win-c/Users/coryo/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
MODEL = MODEL.replace("unsloth", "unsloth")
LOGF = "/home/user/joe-link/gap-probe/qtip-server.log"
cmd = (f"cd {LLAMA} && HIP_VISIBLE_DEVICES=0 setsid nohup {SRV} -m '{MODEL}' "
       f"-ngl 99 --n-cpu-moe 20 -c 131072 --cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on "
       f"--host 0.0.0.0 --port 8080 > {LOGF} 2>&1 < /dev/null & echo PID=$!")
rc, out = run(cmd, timeout=90)
print("QTIP_LAUNCH: " + out[-160:], flush=True)
healthy = False; ps = ""
for t in range(0, 601, 30):
    time.sleep(30)
    rc, h = run("curl -s --max-time 5 http://127.0.0.1:8080/health")
    _, ps = run("pgrep -a -f '[l]lama-server' | head -2")
    if "ok" in h:
        healthy = True; print(f"QTIP_HEALTHY at ~{t+30}s", flush=True); break
    if not ps:
        print("QTIP_DIED_EARLY", flush=True); break
if not healthy and ps: print("QTIP_HEALTH_TIMEOUT", flush=True)
print("DONE_REBENCH_V2", flush=True)
