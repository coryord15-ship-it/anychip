import subprocess
def run(cmd, timeout=60):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
print("=== lines around 'not supported' / 'differ':", flush=True)
print(run("grep -an 'not supported\\|differ\\|SupportedISA' /tmp/probe-v2.log | head -12")[:1200], flush=True)
print("=== lines mentioning assembler path / clang:", flush=True)
print(run("grep -an 'AssemblerPath\\|assembler\\|/opt/rocm\\|llvm-staging\\|rocm-staging' /tmp/probe-v2.log | head -12")[:1400], flush=True)
print("DONE_V2LOG", flush=True)
