#!/usr/bin/env bash
# Joe Link Linux boot-kit — first-boot bootstrap. Idempotent: safe to re-run.
# Run AFTER a plain Ubuntu 24.04 install on the external drive, from the kit folder:
#   bash run-once.sh
# It sets up: build tools, a ROCm venv for gfx1010, Tensile + llama.cpp sources,
# a read-only mount of the Windows drive (models stay where they are),
# and the Linux Joe Link agent as a user service.
set -u
LOG="$HOME/joe-link-bootstrap.log"
exec > >(tee -a "$LOG") 2>&1
echo "=== bootstrap $(date) ==="

# 1) Basics
sudo apt-get update -y
sudo apt-get install -y git python3 python3-venv python3-pip build-essential \
  cmake ninja-build pkg-config libvulkan-dev vulkan-tools ntfs-3g curl

# 2) ROCm venv for the 5700 XT (gfx1010) — same pip-nightly route as the Windows venvs.
#    If the nightly index name differs, this step logs the failure honestly and
#    the rest of the kit still lands; fix the index and re-run.
if [ ! -x "$HOME/gpu-venv/bin/python" ]; then
  python3 -m venv "$HOME/gpu-venv"
  "$HOME/gpu-venv/bin/pip" install --upgrade pip
  "$HOME/gpu-venv/bin/pip" install --index-url https://rocm.nightlies.amd.com/v2/gfx1010-all/ \
    torch 2>&1 | tail -5 || echo "WARN: gfx1010 nightly torch install failed — see log"
fi
"$HOME/gpu-venv/bin/python" -c "import torch; print('torch', torch.__version__, 'hip', torch.version.hip)" \
  || echo "WARN: torch import failed"

# GPU visibility check (needs the amdgpu driver — Ubuntu ships it in-kernel for RDNA1)
command -v rocminfo >/dev/null && rocminfo | grep -A1 "Marketing Name" | head -8 \
  || echo "NOTE: rocminfo not present (userspace ROCm tools come with the pip wheels / apt rocm packages)"

# 3) Sources we build natively on Linux
mkdir -p "$HOME/src"
[ -d "$HOME/src/rocm-libraries" ] || git clone --depth 1 https://github.com/ROCm/rocm-libraries "$HOME/src/rocm-libraries"
[ -d "$HOME/src/llama.cpp" ] || git clone --depth 1 https://github.com/ggml-org/llama.cpp "$HOME/src/llama.cpp"

# 4) Windows drive, mounted READ-ONLY (models and project files stay on the Windows side)
WIN_MNT=/mnt/windows
sudo mkdir -p "$WIN_MNT"
if ! mountpoint -q "$WIN_MNT"; then
  WIN_DEV=$(lsblk -rno NAME,FSTYPE,SIZE | awk '$2=="ntfs"{print $1, $3}' | sort -k2 -h | tail -1 | cut -d" " -f1)
  if [ -n "${WIN_DEV:-}" ]; then
    sudo mount -t ntfs3 -o ro "/dev/$WIN_DEV" "$WIN_MNT" && echo "Windows mounted ro at $WIN_MNT (/dev/$WIN_DEV)" \
      || echo "WARN: NTFS mount failed for /dev/$WIN_DEV"
  else
    echo "NOTE: no NTFS partition found to mount"
  fi
fi
# Point at the LM Studio models if they are over there
if [ -d "$WIN_MNT~/.lmstudio/models" ]; then
  ln -sfn "$WIN_MNT~/.lmstudio/models" "$HOME/models-windows"
  echo "Models linked: ~/models-windows -> LM Studio models on the Windows drive"
fi

# 5) The Linux Joe Link agent
mkdir -p "$HOME/joe-link/jobs"
KIT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cp "$KIT_DIR/agent/joe-link-linux.py" "$HOME/joe-link/joe-link-linux.py"
cp "$KIT_DIR/payload/queue.json" "$HOME/joe-link/queue.json" 2>/dev/null || true
mkdir -p "$HOME/.config/systemd/user"
cat > "$HOME/.config/systemd/user/joe-link.service" <<'UNIT'
[Unit]
Description=Joe Link agent (Linux)
After=network-online.target
[Service]
ExecStart=/usr/bin/python3 %h/joe-link/joe-link-linux.py
Restart=on-failure
[Install]
WantedBy=default.target
UNIT
systemctl --user daemon-reload
systemctl --user enable --now joe-link.service || \
  (nohup python3 "$HOME/joe-link/joe-link-linux.py" > "$HOME/joe-link/agent.log" 2>&1 &)

# 6) Tailscale reminder (one human step — Joe cannot do this part)
if command -v tailscale >/dev/null; then
  tailscale status >/dev/null 2>&1 || echo "ACTION NEEDED: run  sudo tailscale up  once, then Joe can reach this box."
else
  echo "ACTION NEEDED: install Tailscale (https://tailscale.com/download/linux) and run: sudo tailscale up"
fi

echo ""
echo "=================================================="
echo "  LINUX JOE LINK READY (once Tailscale is up)"
echo "  Watch page:  http://<this-box-tailnet-ip>:8799/watch"
echo "  Log:         $LOG"
echo "=================================================="
