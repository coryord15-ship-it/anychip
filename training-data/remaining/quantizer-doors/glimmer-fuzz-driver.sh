#!/bin/bash
cd ~/workspace/quantizer-doors
python3 fill_submit.py glimmer-fuzz-shadow glimmer-fuzz-body.py '{"model":"D:\\our-exl3\\doors\\glimmer\\glimmer-shadow-q8.gguf","label":"glimmer-shadow","outdir":"D:\\our-exl3\\doors\\glimmer\\fuzz","server_bin":"D:\\tools\\llamacpp-vulkan-current\\llama-server.exe","port":8941,"ngl":22,"ctx":8192}' 5400 7200 fuzz-shadow > build-glimmer-fuzz-shadow.log 2>&1
python3 fill_submit.py glimmer-fuzz-q4km glimmer-fuzz-body.py '{"model":"D:\\our-exl3\\doors\\glimmer\\glimmer-baseline-q4km.gguf","label":"glimmer-q4km","outdir":"D:\\our-exl3\\doors\\glimmer\\fuzz","server_bin":"D:\\tools\\llamacpp-vulkan-current\\llama-server.exe","port":8942,"ngl":36,"ctx":8192}' 5400 7200 fuzz-q4km > build-glimmer-fuzz-q4km.log 2>&1
echo FUZZ_CHAIN_COMPLETE
