#!/bin/bash
# 基准测试：从 llama.cpp 响应自带的 timings 字段提取性能
# 用法：bash bench.sh <标签> [重复次数]
set -u

LABEL="${1:-unlabeled}"
N="${2:-3}"
PORT=6006
CSV="/root/autodl-tmp/bench.csv"

[ -f "${CSV}" ] || echo "label,run,prompt_tps,gen_tps,prompt_n,predicted_n,vram_mib" > "${CSV}"

PROMPT="请用大约200字详细解释什么是线性注意力机制，以及它在长上下文场景下相比标准自注意力的优势。"

if ! curl -sf --max-time 5 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    echo "[FAIL] 服务未就绪"
    exit 1
fi

echo "=== 基准测试: ${LABEL} (${N} 次) ==="
for i in $(seq 1 "${N}"); do
    VRAM=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
    RESP=$(curl -s --max-time 300 "http://127.0.0.1:${PORT}/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"${PROMPT}\"}],\"max_tokens\":200,\"temperature\":0.7,\"chat_template_kwargs\":{\"enable_thinking\":false}}")

    PTPS=$(echo "${RESP}" | grep -o '"prompt_per_second":[0-9.]*' | cut -d: -f2)
    GTPS=$(echo "${RESP}" | grep -o '"predicted_per_second":[0-9.]*' | cut -d: -f2)
    PN=$(echo "${RESP}" | grep -o '"prompt_n":[0-9]*' | head -1 | cut -d: -f2)
    GN=$(echo "${RESP}" | grep -o '"predicted_n":[0-9]*' | head -1 | cut -d: -f2)

    [ -z "${PTPS}" ] && PTPS=0
    [ -z "${GTPS}" ] && GTPS=0
    [ -z "${PN}" ] && PN=0
    [ -z "${GN}" ] && GN=0

    echo "${LABEL},${i},${PTPS},${GTPS},${PN},${GN},${VRAM}" >> "${CSV}"
    echo "  [${i}] prompt=${PTPS} t/s | gen=${GTPS} t/s | gen_tokens=${GN} | vram=${VRAM} MiB"
done

echo
echo "已写入 ${CSV}"
