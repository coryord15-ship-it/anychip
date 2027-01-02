import json, os

def out(kind, **kw):
    print("RESULT " + json.dumps({"kind": kind, **kw}), flush=True)

def listdir(p, n=30):
    try:
        return sorted(os.listdir(p))[:n]
    except Exception as e:
        return [f"ERR {e}"]

out("vulkansdk_top", items=listdir(r"D:\tools\VulkanSDK"))
for sub in ["Include", "Lib", "Bin"]:
    out("vulkansdk_" + sub, items=listdir(os.path.join(r"D:\tools\VulkanSDK", sub)))
out("vulkan_h", v=os.path.isfile(r"D:\tools\VulkanSDK\Include\vulkan\vulkan.h"))
out("vulkan_lib", v=os.path.isfile(r"D:\tools\VulkanSDK\Lib\vulkan-1.lib"))
out("headers_repo", items=listdir(r"D:\tools\Vulkan-Headers"))
out("headers_h", v=os.path.isfile(r"D:\tools\Vulkan-Headers\include\vulkan\vulkan.h"))
out("spirv_headers", items=listdir(r"D:\tools\SPIRV-Headers", 10))
src = r"D:\tools\bisect30039\src"
out("gitmodules", text=open(os.path.join(src, ".gitmodules")).read()[:600] if os.path.isfile(os.path.join(src, ".gitmodules")) else "none")
gvk = os.path.join(src, "ggml", "src", "ggml-vulkan")
out("ggml_vulkan_dir", items=listdir(gvk, 40))
print("PROGRESS label=debugsdk done=1 total=1 value=done", flush=True)
