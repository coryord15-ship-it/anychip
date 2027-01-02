#!/usr/bin/env python3
"""Battery session 2 — C1 legs: run the staged LUT-reference harness
on the RADV 9070 XT, then grade the NATIVE FP8 shader lane
(VK_EXT_shader_float8) against the reference definition:
faithfulness first (all-256-code decode via the encode roundtrip +
direct bit constructors where the compiler accepts them),
encode on a directed probe set second."""
import json, os, subprocess, sys, time
_VENV = os.path.expanduser("~/torch211-venv/bin/python")
if "torch211-venv" not in sys.executable and os.path.exists(_VENV):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)] + sys.argv[1:])
import numpy as np

ZB = os.path.expanduser("~/fp8-2000-run-zb/c1_vulkan")
WORK = os.path.expanduser("~/battery-out/s2/c1native")
os.makedirs(WORK, exist_ok=True)
OUT = os.path.expanduser("~/battery-out")
res = {"boundary": {"device": "RX 9070 XT gfx1201 via RADV Vulkan",
                    "date": time.strftime("%Y-%m-%d %H:%M %Z")}}
def beat(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
def sh(cmd, timeout=600, cwd=None):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                           timeout=timeout, cwd=cwd)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"

beat("vk_host LUT reference run (device 0)")
rc, out = sh("./vk_host 0", timeout=300, cwd=ZB)
res['vk_host_rc'] = rc
res['vk_host_tail'] = out[-2500:]
for line in out.splitlines():
    if any(k in line for k in ('CONVERT', 'GEMM', 'ACCUM', 'float8', 'Float8',
                               'PASS', 'FAIL', 'device', 'Device')):
        print("  VK:", line[:200], flush=True)

# ---- reference E4M3FN tables (definition) ----
def e4m3fn_decode(code):
    s = -1.0 if code & 0x80 else 1.0
    e = (code >> 3) & 0xF; m = code & 0x7
    if e == 0xF and m == 0x7:
        return float('nan')
    if e == 0:
        return s * (m / 8.0) * 2.0 ** -6
    return s * (1.0 + m / 8.0) * 2.0 ** (e - 7)
DEC = [e4m3fn_decode(c) for c in range(256)]
MAGS = sorted(set(abs(v) for v in DEC if np.isfinite(v)))
def e4m3fn_encode_rne(x):
    """House reference: RNE, clamp-before-cast, NaN -> 0x7F."""
    if x != x:
        return 0x7F
    if np.isinf(x):
        return 0x7F if x > 0 else 0xFF
    sign = 0x80 if (x < 0 or (x == 0 and np.signbit(x))) else 0
    ax = abs(x)
    vals = np.array(MAGS)
    if ax >= vals[-1]:
        return sign | 0x7E
    i = np.searchsorted(vals, ax)
    lo, hi = vals[i - 1] if i > 0 else 0.0, vals[i]
    d_lo, d_hi = ax - lo, hi - ax
    if d_hi < d_lo:
        pick = hi
    elif d_lo < d_hi:
        pick = lo
    else:
        pick = hi if (int(round(hi / (hi - lo))) % 2 == 0 or lo == 0) else lo
        # tie -> even code: decide by code parity instead
        clo = [c for c in range(128) if DEC[c] == lo]
        chi = [c for c in range(128) if DEC[c] == hi]
        pick = hi if (chi and chi[0] % 2 == 0) else lo
    code = [c for c in range(128) if DEC[c] == pick][0]
    return sign | code

# probes: all positive magnitudes, a few negatives, ties, overflow, specials
probes = list(MAGS) + [-1.0, -288.0, 460.0, 464.0, 470.0, 500.0, 65520.0,
                       2.0 ** -10, 3.0 * 2.0 ** -10, 0.0, -0.0,
                       float('inf'), float('-inf'), float('nan')]
PN = len(probes)

# ---- native shader: tier 1 (bit constructors) ----
shader_t1 = """#version 450
#extension GL_EXT_shader_float8 : require
layout(local_size_x = 64) in;
layout(std430, binding = 0) readonly buffer Codes { uint codes[]; };
layout(std430, binding = 1) writeonly buffer Dec { float dec[]; };
layout(std430, binding = 2) readonly buffer Probes { float probes[]; };
layout(std430, binding = 3) writeonly buffer Enc { uint enc[]; };
void main() {
  uint i = gl_GlobalInvocationID.x;
  if (i < 256u) {
    float8_e4m3_t f = float8_e4m3_t(uint8_t(codes[i]));
    dec[i] = float(f);
  }
  if (i < %d) {
    enc[i] = uint(uint8_t(float8_e4m3_t(probes[i])));
  }
}
""" % PN
shader_t2 = """#version 450
#extension GL_EXT_shader_float8 : require
layout(local_size_x = 64) in;
layout(std430, binding = 2) readonly buffer Probes { float probes[]; };
layout(std430, binding = 3) writeonly buffer Enc { uint enc[]; };
void main() {
  uint i = gl_GlobalInvocationID.x;
  if (i < %d) {
    enc[i] = uint(uint8_t(float8_e4m3_t(probes[i])));
  }
}
""" % PN

HOST = r"""
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define CK(x) do{ VkResult r=(x); if(r!=VK_SUCCESS){ printf("VKERR %d at %s:%d\n", r, __FILE__, __LINE__); return 2; } }while(0)
static uint32_t find_mem(VkPhysicalDevice pd, uint32_t typeBits, VkMemoryPropertyFlags want){
  VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd,&mp);
  for(uint32_t i=0;i<mp.memoryTypeCount;i++)
    if((typeBits>>i&1)&&(mp.memoryTypes[i].propertyFlags&want)==want) return i;
  return 0;
}
int main(int argc, char** argv){
  const char* spv_path = argv[1];
  int full = atoi(argv[2]); /* 1 = tier1 (decode+encode), 0 = encode only */
  FILE* f=fopen(spv_path,"rb"); fseek(f,0,SEEK_END); long sz=ftell(f); fseek(f,0,SEEK_SET);
  uint32_t* spv=malloc(sz); if(fread(spv,1,sz,f)!=(size_t)sz) return 3; fclose(f);
  VkApplicationInfo app={VK_STRUCTURE_TYPE_APPLICATION_INFO}; app.apiVersion=VK_API_VERSION_1_3;
  VkInstanceCreateInfo ici={VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ici.pApplicationInfo=&app;
  VkInstance inst; CK(vkCreateInstance(&ici,0,&inst));
  uint32_t npd=0; vkEnumeratePhysicalDevices(inst,&npd,0);
  VkPhysicalDevice* pds=malloc(npd*sizeof(*pds)); vkEnumeratePhysicalDevices(inst,&npd,pds);
  VkPhysicalDevice pd=0; char pdname[256]="";
  for(uint32_t i=0;i<npd;i++){ VkPhysicalDeviceProperties p; vkGetPhysicalDeviceProperties(pds[i],&p);
    printf("VKDEV %u %s\n", i, p.deviceName);
    if(!pd && strstr(p.deviceName,"9070")){ pd=pds[i]; strncpy(pdname,p.deviceName,255);} }
  if(!pd){ pd=pds[0]; VkPhysicalDeviceProperties p; vkGetPhysicalDeviceProperties(pd,&p); strncpy(pdname,p.deviceName,255); }
  printf("USING %s\n", pdname);
  uint32_t nqf=0; vkGetPhysicalDeviceQueueFamilyProperties(pd,&nqf,0);
  VkQueueFamilyProperties* qfs=malloc(nqf*sizeof(*qfs)); vkGetPhysicalDeviceQueueFamilyProperties(pd,&nqf,qfs);
  uint32_t qf=0; for(uint32_t i=0;i<nqf;i++) if(qfs[i].queueFlags&VK_QUEUE_COMPUTE_BIT){ qf=i; break; }
  float prio=1.0f;
  VkDeviceQueueCreateInfo qci={VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
  qci.queueFamilyIndex=qf; qci.queueCount=1; qci.pQueuePriorities=&prio;
  const char* exts[]={"VK_EXT_shader_float8"};
  VkPhysicalDeviceShaderFloat8FeaturesEXT f8={VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT};
  VkPhysicalDeviceFeatures2 feats={VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2}; feats.pNext=&f8;
  vkGetPhysicalDeviceFeatures2(pd,&feats);
  printf("FEATURES shaderFloat8=%d shaderFloat8CooperativeMatrix=%d\n",
         f8.shaderFloat8, f8.shaderFloat8CooperativeMatrix);
  VkDeviceCreateInfo dci={VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
  dci.queueCreateInfoCount=1; dci.pQueueCreateInfos=&qci;
  dci.enabledExtensionCount=1; dci.ppEnabledExtensionNames=exts; dci.pNext=&feats;
  VkDevice dev; CK(vkCreateDevice(pd,&dci,0,&dev));
  VkQueue q; vkGetDeviceQueue(dev,qf,0,&q);
  /* buffers: codes 256*4, dec 256*4, probes 256*4, enc 256*4 */
  VkBuffer bufs[4]; VkDeviceMemory mems[4]; size_t bsz[4]={1024,1024,1024,1024};
  for(int i=0;i<4;i++){
    VkBufferCreateInfo bci={VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size=bsz[i]; bci.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT; bci.sharingMode=VK_SHARING_MODE_EXCLUSIVE;
    CK(vkCreateBuffer(dev,&bci,0,&bufs[i]));
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev,bufs[i],&mr);
    VkMemoryAllocateInfo mai={VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize=mr.size;
    mai.memoryTypeIndex=find_mem(pd,mr.memoryTypeBits,VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    CK(vkAllocateMemory(dev,&mai,0,&mems[i]));
    CK(vkBindBufferMemory(dev,bufs[i],mems[i],0));
  }
  /* stage inputs from files */
  void* map;
  { FILE* cf=fopen("codes.bin","rb"); uint32_t tmp[256]; if(fread(tmp,4,256,cf)!=256) return 4; fclose(cf);
    vkMapMemory(dev,mems[0],0,bsz[0],0,&map); memcpy(map,tmp,1024); vkUnmapMemory(dev,mems[0]); }
  { FILE* pf=fopen("probes.bin","rb"); float tmp[256]; if(fread(tmp,4,256,pf)!=256) return 5; fclose(pf);
    vkMapMemory(dev,mems[2],0,bsz[2],0,&map); memcpy(map,tmp,1024); vkUnmapMemory(dev,mems[2]); }
  VkDescriptorSetLayoutBinding binds[4];
  for(int i=0;i<4;i++){ binds[i].binding=i; binds[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    binds[i].descriptorCount=1; binds[i].stageFlags=VK_SHADER_STAGE_COMPUTE_BIT; binds[i].pImmutableSamplers=0; }
  VkDescriptorSetLayoutCreateInfo lci={VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  lci.bindingCount=4; lci.pBindings=binds;
  VkDescriptorSetLayout layout; CK(vkCreateDescriptorSetLayout(dev,&lci,0,&layout));
  VkPipelineLayoutCreateInfo plci={VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  plci.setLayoutCount=1; plci.pSetLayouts=&layout;
  VkPipelineLayout pl; CK(vkCreatePipelineLayout(dev,&plci,0,&pl));
  VkDescriptorPoolSize pool={VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,4};
  VkDescriptorPoolCreateInfo dpci={VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  dpci.maxSets=1; dpci.poolSizeCount=1; dpci.pPoolSizes=&pool;
  VkDescriptorPool dpool; CK(vkCreateDescriptorPool(dev,&dpci,0,&dpool));
  VkDescriptorSetAllocateInfo dai={VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  dai.descriptorPool=dpool; dai.descriptorSetCount=1; dai.pSetLayouts=&layout;
  VkDescriptorSet dset; CK(vkAllocateDescriptorSets(dev,&dai,&dset));
  VkDescriptorBufferInfo dbi[4]; VkWriteDescriptorSet wr[4];
  for(int i=0;i<4;i++){ dbi[i].buffer=bufs[i]; dbi[i].offset=0; dbi[i].range=bsz[i];
    wr[i]=(VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    wr[i].dstSet=dset; wr[i].dstBinding=i; wr[i].descriptorCount=1;
    wr[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; wr[i].pBufferInfo=&dbi[i]; }
  vkUpdateDescriptorSets(dev,4,wr,0,0);
  VkShaderModuleCreateInfo smci={VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  smci.codeSize=sz; smci.pCode=spv;
  VkShaderModule sm; CK(vkCreateShaderModule(dev,&smci,0,&sm));
  VkComputePipelineCreateInfo cpci={VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  cpci.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  cpci.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT; cpci.stage.module=sm; cpci.stage.pName="main";
  cpci.layout=pl;
  VkPipeline pipe; CK(vkCreateComputePipelines(dev,0,1,&cpci,0,&pipe));
  VkCommandPoolCreateInfo cpi={VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; cpi.queueFamilyIndex=qf;
  VkCommandPool cpool; CK(vkCreateCommandPool(dev,&cpi,0,&cpool));
  VkCommandBufferAllocateInfo cbai={VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  cbai.commandPool=cpool; cbai.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount=1;
  VkCommandBuffer cb; CK(vkAllocateCommandBuffers(dev,&cbai,&cb));
  VkCommandBufferBeginInfo cbbi={VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  CK(vkBeginCommandBuffer(cb,&cbbi));
  vkCmdBindPipeline(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pipe);
  vkCmdBindDescriptorSets(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pl,0,1,&dset,0,0);
  vkCmdDispatch(cb,4,1,1);
  CK(vkEndCommandBuffer(cb));
  VkSubmitInfo si={VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount=1; si.pCommandBuffers=&cb;
  CK(vkQueueSubmit(q,1,&si,0)); CK(vkQueueWaitIdle(q));
  FILE* of=fopen("out.bin","wb");
  vkMapMemory(dev,mems[1],0,bsz[1],0,&map); fwrite(map,1,1024,of); vkUnmapMemory(dev,mems[1]);
  vkMapMemory(dev,mems[3],0,bsz[3],0,&map); fwrite(map,1,1024,of); vkUnmapMemory(dev,mems[3]);
  fclose(of);
  printf("HOSTDONE full=%d\n", full);
  return 0;
}
"""

beat("writing native shader + host")
open(os.path.join(WORK, 'native_t1.comp'), 'w').write(shader_t1)
open(os.path.join(WORK, 'native_t2.comp'), 'w').write(shader_t2)
open(os.path.join(WORK, 'native_host.c'), 'w').write(HOST)
np.arange(256, dtype=np.uint32).tofile(os.path.join(WORK, 'codes.bin'))
parr = np.zeros(256, dtype=np.float32)
parr[:PN] = np.array(probes, dtype=np.float32)
parr.tofile(os.path.join(WORK, 'probes.bin'))

tier = None
rc, out = sh("glslangValidator --version 2>&1 | head -2; which slangc amdllpc 2>/dev/null; echo done")
res['glslang_version'] = out.strip()[:200]
beat(f"glslang: {res['glslang_version']}")
VARIANTS = [
    "-V --target-env vulkan1.3",
    "-V",
    "--target-env vulkan1.3 -V",
]
for name, src in (('native_t1', shader_t1), ('native_t2', shader_t2)):
    for var in VARIANTS:
        rc, out = sh(f"glslangValidator {var} {name}.comp -o {name}.spv 2>&1", cwd=WORK)
        if rc == 0 and os.path.exists(os.path.join(WORK, name + '.spv')):
            tier = name
            res['shader_tier'] = name
            res['compile_variant'] = var
            beat(f"{name} compiled with '{var}'")
            break
        res.setdefault('shader_compile_failures', []).append({f"{name} [{var}]": out[-300:]})
    if tier:
        break
    beat(f"{name} compile failed under all variants")

if tier:
    rc, out = sh("gcc -O2 native_host.c -o native_host -lvulkan 2>&1", cwd=WORK)
    res['host_build_rc'] = rc
    if rc == 0:
        full = 1 if tier == 'native_t1' else 0
        rc, out = sh(f"./native_host {tier}.spv {full} 2>&1", timeout=300, cwd=WORK)
        res['host_run_rc'] = rc
        res['host_out'] = out[-800:]
        beat(f"host run: {out[-300:]}")
        raw = open(os.path.join(WORK, 'out.bin'), 'rb').read()
        dec = np.frombuffer(raw[:1024], dtype=np.float32)
        enc = np.frombuffer(raw[1024:2048], dtype=np.uint32)
        # decode grading (tier1 only)
        if full:
            mism = []
            for c in range(256):
                want = DEC[c]
                got = float(dec[c])
                if want != want:
                    ok = got != got
                else:
                    ok = got == want
                if not ok:
                    mism.append({'code': c, 'want': want, 'got': got})
            res['decode_mismatches'] = mism
            res['decode_exact'] = 256 - len(mism)
            beat(f"native decode: {256 - len(mism)}/256 exact")
        # encode grading
        emism = []
        for i, p in enumerate(probes):
            want = e4m3fn_encode_rne(p)
            got = int(enc[i]) & 0xFF
            if got != want:
                emism.append({'probe': str(p), 'want': want, 'got': got})
        res['encode_mismatches'] = emism
        res['encode_exact'] = f"{PN - len(emism)}/{PN}"
        beat(f"native encode: {PN - len(emism)}/{PN} exact; mismatches {emism[:6]}")

with open(os.path.join(OUT, 's2_c1.json'), 'w') as f:
    json.dump(res, f, indent=1, default=str)
print(json.dumps({k: res[k] for k in res if k not in ('vk_host_tail',)}, indent=1, default=str)[:2500], flush=True)
beat("c1 complete")
