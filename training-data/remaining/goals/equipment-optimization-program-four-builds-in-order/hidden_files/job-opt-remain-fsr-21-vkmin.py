import subprocess, os, time
def run(c,t=120):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t)
        return (r.stdout+r.stderr).strip()
    except subprocess.TimeoutExpired:
        return f"TIMEOUT after {t}s: {c[:80]}"
def sec(t): print(f"\n===== {t} =====", flush=True)
def stream(cmd, t=150, env=None):
    e = dict(os.environ); e.update(env or {})
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=e, bufsize=1)
    start = time.time(); killed = False
    try:
        for line in p.stdout:
            print(line, end="", flush=True)
            if time.time() - start > t:
                p.kill(); killed = True; break
    finally:
        try: rc = p.wait(timeout=15)
        except Exception: p.kill(); rc = p.wait()
    print(f"STREAM_RC {rc} killed_by_stream_timeout={killed}", flush=True)
W="~/fsr-work"
VKMIN = r'''
#include <windows.h>
#include <cstdio>
#include <vulkan/vulkan.h>
int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    printf("VKMIN_START\n");
    HMODULE h = LoadLibraryA("vulkan-1.dll");
    printf("LIB %p\n", (void*)h);
    auto gipa = (PFN_vkGetInstanceProcAddr)GetProcAddress(h, "vkGetInstanceProcAddr");
    auto pCreate = (PFN_vkCreateInstance)gipa(nullptr, "vkCreateInstance");
    VkApplicationInfo ai{ VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "vkmin", 1, "vkmin", 1, VK_API_VERSION_1_3 };
    VkInstanceCreateInfo ci{ VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &ai, 0, nullptr, 0, nullptr };
    VkInstance inst = nullptr;
    printf("BEFORE_CREATE\n");
    VkResult vr = pCreate(&ci, nullptr, &inst);
    printf("CREATE vr=%d inst=%p\n", (int)vr, (void*)inst);
    auto pEnum = (PFN_vkEnumeratePhysicalDevices)gipa(inst, "vkEnumeratePhysicalDevices");
    uint32_t n = 0; pEnum(inst, &n, nullptr);
    printf("NDEV %u\n", n);
    printf("VKMIN_DONE\n");
    return 0;
}
'''
sec("JOB ENV (display vars)")
print(run("env | grep -iE '^(DISPLAY|WAYLAND_DISPLAY|XDG_RUNTIME_DIR|DBUS)' || echo NO_DISPLAY_VARS"))
sec("WRITE + COMPILE VKMIN")
open(f"{W}/host/vkmin.cpp","w").write(VKMIN)
print(run(f"{W}/llvm-mingw/bin/x86_64-w64-mingw32-clang++ -O1 -static-libgcc -static-libstdc++ -I{W}/Vulkan-Headers/include {W}/host/vkmin.cpp -o {W}/host/vkmin.exe 2>&1 | tail -5; ls -la {W}/host/vkmin.exe"))
sec("CLEAN LEFTOVERS")
print(run(f"WINEPREFIX={W}/pfx {W}/proton-ge/files/bin/wineserver -k 2>/dev/null; sleep 1; pkill -x wineserver; echo CLEANED"))
sec("VKMIN RUN A: DISPLAY inherited from job env")
stream(f"timeout 130 {W}/proton-ge/files/bin/wine {W}/host/vkmin.exe", t=150, env={"WINEPREFIX": f"{W}/pfx", "WINEDEBUG": "-all"})
sec("CLEAN BETWEEN")
print(run(f"WINEPREFIX={W}/pfx {W}/proton-ge/files/bin/wineserver -k 2>/dev/null; sleep 1; pkill -x wineserver; echo CLEANED2"))
sec("VKMIN RUN B: DISPLAY blanked")
stream(f"timeout 130 {W}/proton-ge/files/bin/wine {W}/host/vkmin.exe", t=150, env={"WINEPREFIX": f"{W}/pfx", "WINEDEBUG": "-all", "DISPLAY": ""})
print("[done] fsr-vkmin", flush=True)
time.sleep(10)
