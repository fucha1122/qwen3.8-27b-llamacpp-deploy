#!/bin/bash
# 启动 llama-server 并检查就绪状态
set -u

BIN="/root/autodl-tmp/llama.cpp-full/llama.cpp-b13171/build/bin"
MODEL="/root/autodl-tmp/models/Qwen3.8-27B/Qwen3.8-27B-UD-Q4_K_M.gguf"
LOG="/root/autodl-tmp/server.log"
CTX="${1:-65536}"

export LD_LIBRARY_PATH="${BIN}:${LD_LIBRARY_PATH:-}"
export PATH="${BIN}:${PATH}"

echo "[$(date '+%T')] 关闭旧实例"
pkill -f "llama-server" 2>/dev/null || true
sleep 2

echo "[$(date '+%T')] 启动 llama-server (ctx=${CTX}, ngl=99, port=6006)"
nohup "${BIN}/llama-server" \
    -m "${MODEL}" \
    -c "${CTX}" \
    -ngl 99 \
    --host 0.0.0.0 \
    --port 6006 \
    -fa on \
    --jinja \
    --metrics \
    > "${LOG}" 2>&1 &
SRV=$!
echo "  PID=${SRV}"

echo "[$(date '+%T')] 等待加载（最长 5 分钟）"
for i in $(seq 1 60); do
    if curl -sf --max-time 3 "http://127.0.0.1:6006/health" >/dev/null 2>&1; then
        echo "[$(date '+%T')] [OK] 服务就绪（等待 $((i*5)) 秒）"
        break
    fi
    if ! kill -0 "${SRV}" 2>/dev/null; then
        echo "[$(date '+%T')] [FAIL] 进程已退出"
        tail -25 "${LOG}"
        exit 1
    fi
    sleep 5
done

echo
echo "=== 启动日志关键行 ==="
grep -aE "loading|loaded|CUDA|error|listening|model size|n_ctx|n_gpu_layers|offload" "${LOG}" | tail -15

echo
echo "=== health ==="
curl -s -o /dev/null -w "HTTP %{http_code}\n" --max-time 5 "http://127.0.0.1:6006/health"

echo
echo "=== 显存 ==="
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
