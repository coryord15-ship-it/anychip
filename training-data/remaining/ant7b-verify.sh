#!/data/data/com.termux/files/usr/bin/bash
# Ant #1 brain swap v2: 3B -> Qwen2.5-7B-Instruct Q4_K_M.
# v1 FAILED (Oct 21): Qwen ships this quant SPLIT into two files
# (qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf + -00002-of-00002.gguf).
# v1's single-file URL 404'd and curl without -f saved the error page as the model.
# v2 rules: download BOTH parts with curl -f, verify each is >1 GB on disk,
# and only THEN stop the 3B. Any failure aborts with the 3B untouched.
# llama-server loads part 1 and finds part 2 beside it automatically.
# Run via Ant-7B-Test.bat (the PC types the launch line). 3B file + boot script untouched.
cd ~ || exit 1
BASE="https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF/resolve/main"
P1=qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf
P2=qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf
rm -f qwen2.5-7b-instruct-q4_k_m.gguf
get() {
  if [ -f "$1" ] && [ "$(stat -c%s "$1" 2>/dev/null || echo 0)" -gt 1000000000 ]; then
    echo "$1 already here ($(stat -c%s "$1") bytes) - skipping download."
  else
    echo "Downloading $1 (this takes a while - progress bar below)..."
    curl -fL --retry 3 -o "$1.tmp" "$BASE/$1" || { echo "DOWNLOAD FAILED for $1 - tell Joe. The 3B was NOT touched."; rm -f "$1.tmp"; exit 1; }
    mv "$1.tmp" "$1"
  fi
  SZ=$(stat -c%s "$1")
  echo "$1 on disk = $SZ bytes"
  [ "$SZ" -gt 1000000000 ] || { echo "FILE TOO SMALL - bad download. Tell Joe. The 3B was NOT touched."; exit 1; }
}
get "$P1"
get "$P2"
echo "Both parts verified. Stopping the 3B server..."
pkill -f llama-server 2>/dev/null
sleep 2
echo "Starting the 7B server (performance cores, same settings as the 3B)..."
nohup llama-server -m "$P1" --host 127.0.0.1 --port 8080 -c 4096 -t 4 -tb 4 > ~/server7b.log 2>&1 &
sleep 35
tail -6 ~/server7b.log
echo "If the log above says 'listening on http://127.0.0.1:8080' the 7B ant is UP. Tell Joe."
