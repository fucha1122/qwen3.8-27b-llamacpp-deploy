#!/bin/bash
# 启动 llama-server 并启用 MTP 投机解码
# 用法：bash start_server_mtp.sh <draft_depth> [ctx]
set -u

BIN="/root/autodl-tmp/llama.cpp-full/llama.cpp-b13171/build/bin"
MODEL="/root/autodl-tmp/models/Qwen3.8-27B/Qwen3.8-27B-UD-Q4_K_M.gguf"
DRAFT="/root/autodl-tmp/models/Qwen3.8-27B/mtp-Qwen3.8-27B-Q4_0.gguf"
LOG="/root/autodl-tmp/server_mtp.log"
DEPTH="${1:-2}"
CTX="${2:-65536}"

export LD_LIBRARY_PATH="${BIN}:${LD_LIBRARY_PATH:-}"
export PATH="${BIN}:${PATH}"

echo "[$(date '+%T')] 关闭旧实例"
pkill -f "llama-server" 2>/dev/null || true
sleep 2

if [ ! -f "${DRAFT}" ]; then
    echo "[FAIL] draft 模型不存在: ${DRAFT}"
    exit 1
fi

echo "[$(date '+%T')] 启动（MTP depth=${DEPTH}, ctx=${CTX}）"
nohup "${BIN}/llama-server" \
    -m "${MODEL}" \
    -md "${DRAFT}" \
    --spec-draft-n-max "${DEPTH}" \
    --spec-draft-ngl 99 \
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

echo "[$(date '+%T')] 等待就绪（最长 5 分钟）"
for i in $(seq 1 60); do
    if curl -sf --max-time 3 "http://127.0.0.1:6006/health" >/dev/null 2>&1; then
        echo "[$(date '+%T')] [OK] 就绪（等待 $((i*5)) 秒）"
        break
    fi
    if ! kill -0 "${SRV}" 2>/dev/null; then
        echo "[$(date '+%T')] [FAIL] 进程退出"
        tail -20 "${LOG}"
        exit 1
    fi
    sleep 5
done

echo
echo "=== 显存 ==="
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
echo "=== draft 相关日志 ==="
grep -aiE "draft|spec" "${LOG}" | head -6
