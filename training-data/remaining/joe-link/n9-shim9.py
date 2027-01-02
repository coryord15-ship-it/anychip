# n9-shim4.py -- N9 job A7: glslc shim v2 -- like v1 but textually
# inlines #include directives (recursive, glslc-style resolution)
# before handing the shader to glslang. Rebuild, smoke, reconfigure
# not needed (same exe path), then it stops -- build is a later job.
# ASCII only.
import os
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = r"D:\YourProject\moe-arm2\pr32395-build"
SRC = os.path.join(ROOT, "src")
DEPS = os.path.join(ROOT, "deps")
SHIMDIR = os.path.join(DEPS, "glslc-shim")
SHIM = os.path.join(SHIMDIR, "glslc.exe")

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
static const char* SHADER_DIR =
    "D:\\YourProject\\moe-arm2\\pr32395-build\\src\\ggml\\src\\ggml-vulkan\\vulkan-shaders";

static std::string quote(const std::string& s) {
    if (s.find_first_of(" \t\"") == std::string::npos) return s;
    std::string out = "\"";
    for (char c : s) { if (c == '"') out += '\\'; out += c; }
    out += "\"";
    return out;
}

static std::string dir_of(const std::string& p) {
    size_t pos = p.find_last_of("\\/");
    return pos == std::string::npos ? std::string() : p.substr(0, pos);
}

static bool file_exists(const std::string& p) {
    DWORD a = GetFileAttributesA(p.c_str());
    return a != INVALID_FILE_ATTRIBUTES &&
           !(a & FILE_ATTRIBUTE_DIRECTORY);
}

static bool read_file(const std::string& path, std::string& out) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    char buf[65536]; size_t n;
    out.clear();
    while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0)
        out.append(buf, n);
    std::fclose(f);
    return true;
}

static std::string top_dir;  // dir of the top-level input file
static std::vector<std::string> g_deps;

static bool expand(const std::string& path, std::string& out,
                   int depth) {
    if (depth > 32) return false;
    std::string text;
    if (!read_file(path, text)) return false;
    std::string cur_dir = dir_of(path);
    size_t i = 0;
    while (i < text.size()) {
        size_t eol = text.find('\n', i);
        if (eol == std::string::npos) eol = text.size();
        std::string line = text.substr(i, eol - i);
        // trim leading spaces
        size_t s = line.find_first_not_of(" \t\r");
        std::string t = (s == std::string::npos) ? "" :
                        line.substr(s);
        bool handled = false;
        if (t.rfind("#include", 0) == 0) {
            size_t q1 = t.find_first_of("\"<");
            size_t q2 = (q1 == std::string::npos) ? q1 :
                t.find_first_of("\">", q1 + 1);
            if (q1 != std::string::npos &&
                q2 != std::string::npos) {
                std::string inc = t.substr(q1 + 1, q2 - q1 - 1);
                std::string cand;
                const std::string dirs[4] = {cur_dir, top_dir,
                                             SHADER_DIR, "."};
                for (auto& d : dirs) {
                    std::string c = d.empty() ? inc :
                        d + "\\" + inc;
                    if (file_exists(c)) { cand = c; break; }
                }
                if (!cand.empty()) {
                    g_deps.push_back(cand);
                    std::string sub;
                    if (expand(cand, sub, depth + 1)) {
                        out += sub;
                        if (sub.empty() ||
                            sub.back() != '\n') out += "\n";
                        handled = true;
                    }
                }
            }
        }
        if (!handled) {
            out += line;
            if (eol < text.size()) out += "\n";
        }
        i = eol + 1;
    }
    return true;
}

int main(int argc, char** argv) {
    std::string out_path, stage = "comp", target_env, input;
    std::string depfile;
    std::vector<std::string> passthrough;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "-o" && i + 1 < argc) {
            out_path = argv[++i];
        } else if (a == "-MF" && i + 1 < argc) {
            depfile = argv[++i];
        } else if (a == "-MT" && i + 1 < argc) {
            i++;  // skip dep target name
        } else if (a == "-MD" || a == "-M" || a == "-MM" ||
                   a == "-MG" || a == "-MP") {
            // dependency flags without separate args: drop
        } else if (a.rfind("-fshader-stage=", 0) == 0) {
            stage = a.substr(15);
        } else if (a == "-fshader-stage" && i + 1 < argc) {
            stage = argv[++i];
        } else if (a.rfind("--target-env=", 0) == 0) {
            target_env = a.substr(13);
        } else if (a == "--target-env" && i + 1 < argc) {
            target_env = argv[++i];
        } else if (a == "-D" && i + 1 < argc) {
            passthrough.push_back("-D" +
                                  std::string(argv[++i]));
        } else if (a == "-I" && i + 1 < argc) {
            passthrough.push_back("-I" +
                                  std::string(argv[++i]));
        } else if (a.rfind("-D", 0) == 0 ||
                   a.rfind("-I", 0) == 0) {
            passthrough.push_back(a);
        } else if (!a.empty() && a[0] == '-') {
            // -O*, -g*, and any other glslc-only flag: drop
        } else if (input.empty()) {
            input = a;
        }
    }
    auto stripq = [](std::string s) {
        if (s.size() >= 2 && s.front() == '"' && s.back() == '"')
            return s.substr(1, s.size() - 2);
        return s;
    };
    input = stripq(input);
    out_path = stripq(out_path);
    depfile = stripq(depfile);
    if (input.empty()) {
        std::fprintf(stderr, "glslc-shim: no input file\n");
        return 1;
    }
    if (stage == "compute") stage = "comp";
    else if (stage == "vertex") stage = "vert";
    else if (stage == "fragment") stage = "frag";
    else if (stage == "geometry") stage = "geom";

    // inline includes into a temp copy
    top_dir = dir_of(input);
    std::string expanded;
    std::string real_input = input;
    char tmpdir[MAX_PATH];
    GetTempPathA(MAX_PATH, tmpdir);
    std::string tmp_src;
    if (expand(input, expanded, 0)) {
        std::string base = input.substr(
            input.find_last_of("\\/") + 1);
        char uniq[64];
        std::snprintf(uniq, sizeof(uniq), "glslc_shim_%lu_%lu_",
                      (unsigned long)GetCurrentProcessId(),
                      (unsigned long)GetTickCount());
        tmp_src = std::string(tmpdir) + uniq + base;
        FILE* f = std::fopen(tmp_src.c_str(), "wb");
        if (f) {
            std::fwrite(expanded.data(), 1, expanded.size(), f);
            std::fclose(f);
            real_input = tmp_src;
        }
    }

    bool to_stdout = (out_path == "-") || out_path.empty();
    char tmpname[MAX_PATH];
    std::string real_out = out_path;
    if (to_stdout) {
        GetTempFileNameA(tmpdir, "gls", 0, tmpname);
        real_out = tmpname;
    }
    std::string cmd = quote(GLSLANG) + " -V";
    if (!target_env.empty()) cmd += " --target-env " + target_env;
    cmd += " -S " + stage;
    for (auto& p : passthrough) cmd += " " + quote(p);
    cmd += " -o " + quote(real_out) + " " + quote(real_input);
    std::vector<char> buf(cmd.begin(), cmd.end());
    buf.push_back('\0');
    // capture glslang's stderr so its bare filename banner line can
    // be filtered out (glslc is silent on success; shaders-gen
    // treats ANY stderr output as failure)
    char errname[MAX_PATH];
    GetTempFileNameA(tmpdir, "gle", 0, errname);
    SECURITY_ATTRIBUTES sa;
    ZeroMemory(&sa, sizeof(sa));
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;
    HANDLE herr = CreateFileA(errname, GENERIC_WRITE, FILE_SHARE_READ,
                              &sa, CREATE_ALWAYS,
                              FILE_ATTRIBUTE_NORMAL, nullptr);
    STARTUPINFOA si; PROCESS_INFORMATION pi;
    ZeroMemory(&si, sizeof(si)); si.cb = sizeof(si);
    ZeroMemory(&pi, sizeof(pi));
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
    si.hStdOutput = GetStdHandle(STD_OUTPUT_HANDLE);
    si.hStdError = herr;
    if (!CreateProcessA(nullptr, buf.data(), nullptr, nullptr, TRUE,
                        0, nullptr, nullptr, &si, &pi)) {
        std::fprintf(stderr, "glslc-shim: glslang launch failed\n");
        if (herr != INVALID_HANDLE_VALUE) CloseHandle(herr);
        return 1;
    }
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD rc = 1;
    GetExitCodeProcess(pi.hProcess, &rc);
    CloseHandle(pi.hProcess); CloseHandle(pi.hThread);
    if (herr != INVALID_HANDLE_VALUE) CloseHandle(herr);
    {
        std::string etext;
        if (read_file(errname, etext)) {
            size_t i = 0;
            while (i < etext.size()) {
                size_t eol = etext.find('\n', i);
                if (eol == std::string::npos) eol = etext.size();
                std::string line = etext.substr(i, eol - i);
                std::string t = line;
                while (!t.empty() && (t.back() == '\r' ||
                       t.back() == ' ' || t.back() == '\t'))
                    t.pop_back();
                if (t != real_input && t != input &&
                    t != tmp_src && !t.empty())
                    std::fprintf(stderr, "%s\n", line.c_str());
                else if (t.empty() && rc != 0)
                    std::fprintf(stderr, "\n");
                i = eol + 1;
            }
        }
        DeleteFileA(errname);
    }
    if (!tmp_src.empty()) DeleteFileA(tmp_src.c_str());
    if (rc == 0 && !depfile.empty()) {
        FILE* df = std::fopen(depfile.c_str(), "wb");
        if (df) {
            std::string line = out_path + ": " + input;
            for (auto& d : g_deps) line += " " + d;
            line += "\n";
            std::fwrite(line.data(), 1, line.size(), df);
            std::fclose(df);
        }
    }
    if (to_stdout) {
        if (rc == 0) {
            FILE* f = std::fopen(real_out.c_str(), "rb");
            if (f) {
                _setmode(_fileno(stdout), _O_BINARY);
                char chunk[65536]; size_t n;
                while ((n = std::fread(chunk, 1, sizeof(chunk),
                                       f)) > 0)
                    std::fwrite(chunk, 1, n, stdout);
                std::fclose(f);
            }
        }
        DeleteFileA(real_out.c_str());
    }
    return (int)rc;
}
"""

os.makedirs(SHIMDIR, exist_ok=True)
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
print("build tail:", ((r.stdout or "") + (r.stderr or ""))[-400:],
      flush=True)
print("shim exists:", os.path.isfile(SHIM), flush=True)
if not os.path.isfile(SHIM):
    print("SHIM BUILD FAILED", flush=True)
    sys.exit(1)

# smoke 1: feature shader (stdout mode)
feat = os.path.join(SRC, "ggml", "src", "ggml-vulkan",
                    "vulkan-shaders", "feature-tests",
                    "coopmat.comp")
r = subprocess.run([SHIM, "-o", "-", "-fshader-stage=compute",
                    "--target-env=vulkan1.3", feat],
                   capture_output=True, timeout=300)
print("smoke1 rc:", r.returncode, "magic ok:",
      (r.stdout or b"")[:4] == b"\x03\x02\x23\x07", flush=True)

# smoke 2: a real shader with includes (file-out mode). Undefined
# variant macros may legitimately fail; include errors must not.
real = os.path.join(SRC, "ggml", "src", "ggml-vulkan",
                    "vulkan-shaders", "copy_from_quant.comp")
out = os.path.join(DEPS, "smoke2.spv")
if os.path.isfile(out):
    os.remove(out)
r = subprocess.run([SHIM, "-fshader-stage=compute",
                    "--target-env=vulkan1.3", real, "-o", out],
                   capture_output=True, timeout=300)
err = (r.stderr or b"").decode("utf-8", "replace")
print("smoke2 rc:", r.returncode, "spv:",
      os.path.getsize(out) if os.path.isfile(out) else None,
      flush=True)
print("smoke2 has include error:", "#include" in err, flush=True)
print("smoke2 stderr head:", err[:600], flush=True)
print("\nN9-SHIM4 DONE", flush=True)
