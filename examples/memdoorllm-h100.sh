#!/bin/bash
# Run at start on a vast.ai machine (hyperscalr up --onstart): Go, memdoorllm built
# with ggml's CUDA kernels at MEMDOORLLM_REF, and the 27B pulled. The log is
# /root/memdoorllm-setup.log; /root/memdoorllm-ready is written when it is done.
set -euo pipefail
exec > /root/memdoorllm-setup.log 2>&1
MEMDOORLLM_REF=${MEMDOORLLM_REF:-main}
MODEL=${MODEL:-Qwen3.8-27B-4bit}
export DEBIAN_FRONTEND=noninteractive
apt-get -qq update && apt-get -qq install -y git cmake build-essential curl ca-certificates
if ! /usr/local/go/bin/go version 2>/dev/null | grep -q go1.25; then
  curl -fsSL https://go.dev/dl/go1.25.0.linux-amd64.tar.gz -o /tmp/go.tgz
  rm -rf /usr/local/go && tar -C /usr/local -xzf /tmp/go.tgz
fi
export PATH=/usr/local/go/bin:/usr/local/cuda/bin:$PATH
[ -d /root/memdoorllm ] || git clone -q https://github.com/guregodevo/memdoorllm.git /root/memdoorllm
cd /root/memdoorllm && git fetch -q && git checkout -q "$MEMDOORLLM_REF"
bash scripts/fetch-ggml.sh --cuda
make tokenizer-lib
go build -tags ggml -o /usr/local/bin/memdoorllm ./cmd/memdoorllm
memdoorllm version
MEMDOORLLM_GGML_DEVICE=gpu memdoorllm pull "$MODEL"
touch /root/memdoorllm-ready
