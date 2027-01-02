#!/usr/bin/env python3
import os, glob
for pat in ('/mnt/nvme-stage/models/llm/meta-models/*', '/mnt/nvme-stage/models/llm/*',
            '/mnt/nvme-stage/models/llm/meta-models/Muse-Glimmer-1.5-30B-GGUF/*',
            '/mnt/nvme-stage/models/llm/unsloth/Qwen4-35B-A3B-GGUF/*'):
    print(pat, '->', [os.path.basename(x) for x in glob.glob(pat)][:12], flush=True)
print('DONE', flush=True)
