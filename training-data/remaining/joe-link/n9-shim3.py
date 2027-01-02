# n9-shim.py -- N9 job A4: build a glslc-compatible shim over the
# local glslang 16.6 (translates the two invocation shapes llama.cpp
# uses), smoke-test it on the coopmat feature shader, then configure.
# ASCII only. Everything stays inside pr32395-build.
import os
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = r"D:\YourProject\moe-arm2\pr32395-build"
SRC = os.path.join(ROOT, "src")
DEPS = os.path.join(ROOT, "deps")
HDR_INST = os.path.join(DEPS, "vkheaders")
LIB = os.path.join(DEPS, "vk", "lib", "vulkan-1.lib")
GLSLANG = os.path.join(DEPS, "glslang", "bin", "glslang.exe")
SHIMDIR = os.path.join(DEPS, "glslc-shim")
SHIM = os.path.join(SHIMDIR, "glslc.exe")
os.makedirs(SHIMDIR, exist_ok=True)

SHIM_CPP = r"""
#include <cstdio>
#include <fcntl.h>
#include <io.h>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <windows.h>

static const char* GLSLANG =
    "D:\\YourProject\\moe-arm2\\pr32395-build\\deps\\glslang\\bin\\glslang.exe";

static std::string quote(const std::string& s) {
    if (s.find_first_of(" \t\"") == std::string::npos) return s;
    std::string out = "\"";
    for (char c : s) { if (c == '"') out += '\\'; out += c; }
    out += "\"";
    return out;
}

int main(int argc, char** argv) {
    std::string out_path, stage = "comp", target_env, input;
    std::vector<std::string> passthrough;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "-o" && i + 1 < argc) {
            out_path = argv[++i];
        } else if (a.rfind("-fshader-stage=", 0) == 0) {
            stage = a.substr(15);
        } else if (a == "-fshader-stage" && i + 1 < argc) {
            stage = argv[++i];
        } else if (a.rfind("--target-env=", 0) == 0) {
            target_env = a.substr(13);
        } else if (a == "--target-env" && i + 1 < argc) {
            target_env = argv[++i];
        } else if (a.rfind("-D", 0) == 0 || a.rfind("-I", 0) == 0) {
            passthrough.push_back(a);
        } else if (!a.empty() && a[0] == '-') {
            // drop other glslc-only flags
        } else {
            input = a;
        }
    }
    if (input.empty()) {
        std::fprintf(stderr, "glslc-shim: no input file\n");
        return 1;
    }
    bool to_stdout = (out_path == "-") || out_path.empty();
    char tmpname[MAX_PATH];
    std::string real_out = out_path;
    if (to_stdout) {
        char tmpdir[MAX_PATH];
        GetTempPathA(MAX_PATH, tmpdir);
        GetTempFileNameA(tmpdir, "gls", 0, tmpname);
        real_out = tmpname;
    }
    std::string cmd = quote(GLSLANG) + " -V";
    if (!target_env.empty()) cmd += " --target-env " + target_env;
    if (stage == "compute") stage = "comp";
    else if (stage == "vertex") stage = "vert";
    else if (stage == "fragment") stage = "frag";
    else if (stage == "geometry") stage = "geom";
    cmd += " -S " + stage;
    for (auto& p : passthrough) cmd += " " + quote(p);
    cmd += " -o " + quote(real_out) + " " + quote(input);
    std::vector<char> buf(cmd.begin(), cmd.end());
    buf.push_back('\0');
    STARTUPINFOA si; PROCESS_INFORMATION pi;
    ZeroMemory(&si, sizeof(si)); si.cb = sizeof(si);
    ZeroMemory(&pi, sizeof(pi));
    if (!CreateProcessA(nullptr, buf.data(), nullptr, nullptr, TRUE,
                        0, nullptr, nullptr, &si, &pi)) {
        std::fprintf(stderr, "glslc-shim: failed to launch glslang\n");
        return 1;
    }
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD rc = 1;
    GetExitCodeProcess(pi.hProcess, &rc);
    CloseHandle(pi.hProcess); CloseHandle(pi.hThread);
    if (rc == 0 && to_stdout) {
        FILE* f = std::fopen(real_out.c_str(), "rb");
        if (f) {
            _setmode(_fileno(stdout), 0x8000 /*_O_BINARY*/);
            char chunk[65536]; size_t n;
            while ((n = std::fread(chunk, 1, sizeof(chunk), f)) > 0)
                std::fwrite(chunk, 1, n, stdout);
            std::fclose(f);
        }
        DeleteFileA(real_out.c_str());
    } else if (to_stdout) {
        DeleteFileA(real_out.c_str());
    }
    return (int)rc;
}
"""

with open(os.path.join(SHIMDIR, "glslc_shim.cpp"), "w") as f:
    f.write(SHIM_CPP)

VCVARS = (r"C:\Program Files\Microsoft Visual Studio\2022"
          r"\Community\VC\Auxiliary\Build\vcvars64.bat")
bat = os.path.join(SHIMDIR, "build_shim.bat")
with open(bat, "w") as f:
    f.write('@echo off\r\ncall "' + VCVARS + '"\r\n'
            'cl /nologo /O2 /EHsc /Fe:"' + SHIM + '" "'
            + os.path.join(SHIMDIR, "glslc_shim.cpp") + '"\r\n')
r = subprocess.run(["cmd", "/c", bat], capture_output=True,
                   text=True, timeout=600, cwd=SHIMDIR)
print("shim build tail:", ((r.stdout or "") + (r.stderr or "")
                           )[-600:], flush=True)
print("shim exists:", os.path.isfile(SHIM), flush=True)
if not os.path.isfile(SHIM):
    print("SHIM BUILD FAILED", flush=True)
    sys.exit(1)

# smoke test: exact CMake feature-test shape, coopmat shader
feat = os.path.join(SRC, "ggml", "src", "ggml-vulkan",
                    "vulkan-shaders", "feature-tests", "coopmat.comp")
print("feature shader exists:", os.path.isfile(feat), flush=True)
r = subprocess.run([SHIM, "-o", "-", "-fshader-stage=compute",
                    "--target-env=vulkan1.3", feat],
                   capture_output=True, timeout=300)
print("smoke rc:", r.returncode, flush=True)
print("smoke stdout bytes:", len(r.stdout or b""), flush=True)
magic = (r.stdout or b"")[:4]
print("SPIR-V magic ok:", magic == b"\x03\x02\x23\x07", flush=True)
print("smoke stderr:", (r.stderr or b"").decode(
    "utf-8", "replace")[:500], flush=True)
if r.returncode != 0 or magic != b"\x03\x02\x23\x07":
    print("SMOKE TEST FAILED", flush=True)
    sys.exit(1)

# configure
env = dict(os.environ)
cmd = ["cmake", "-S", SRC, "-B", os.path.join(ROOT, "build"),
       "-G", "Visual Studio 17 2022", "-A", "x64",
       "-DGGML_VULKAN=ON", "-DLLAMA_CURL=OFF",
       "-DVulkan_INCLUDE_DIR=" + os.path.join(HDR_INST, "include"),
       "-DVulkan_LIBRARY=" + LIB,
       "-DVulkan_GLSLC_EXECUTABLE=" + SHIM]
print("+", " ".join(cmd), flush=True)
r = subprocess.run(cmd, timeout=1200, env=env, capture_output=True,
                   text=True)
out = (r.stdout or "") + (r.stderr or "")
for line in out.splitlines():
    low = line.lower()
    if any(k in low for k in ("vulkan", "glslc", "supported",
                              "error", "coopmat", "shader")):
        print("   ", line, flush=True)
print("CONFIGURE rc:", r.returncode, flush=True)
print("\nN9-SHIM DONE", flush=True)
