#!/bin/bash
# 真实长上下文测试：喂足量 token 的 prompt，测预填充与 decode
# 用法：bash bench_long.sh <目标token数>
set -u

LEVEL="${1:-32000}"
PORT=6006
REQ="/root/autodl-tmp/req_${LEVEL}.json"
export PATH="/root/miniconda3/bin:${PATH}"

# 生成填充文本：中文约 1 字 1 token，每句 28 字
REPEAT=$(( LEVEL / 28 ))
python3 - "$REPEAT" "$REQ" <<'PYEOF'
import json, sys
n = int(sys.argv[1])
out = sys.argv[2]
filler = "这是一段用于测试长上下文性能的填充文本内容没有特殊含义。"
prompt = filler * n + "\n\n请用一句话总结上面这段文字在说什么。"
with open(out, "w", encoding="utf-8") as f:
    json.dump({"prompt": prompt, "n_predict": 64, "temperature": 0.7}, f, ensure_ascii=False)
PYEOF

SIZE=$(stat -c%s "${REQ}" 2>/dev/null || echo 0)
echo "=== 目标 ~${LEVEL} tokens, 请求文件 ${SIZE} 字节 ==="

START=$(date +%s%N)
RESP=$(curl -s --max-time 900 "http://127.0.0.1:${PORT}/completion" \
    -H "Content-Type: application/json" -d @"${REQ}")
END=$(date +%s%N)
WALL_MS=$(( (END - START) / 1000000 ))

PN=$(echo "${RESP}" | grep -o '"prompt_n":[0-9]*' | head -1 | cut -d: -f2)
PTPS=$(echo "${RESP}" | grep -o '"prompt_per_second":[0-9.]*' | head -1 | cut -d: -f2)
PMS=$(echo "${RESP}" | grep -o '"prompt_ms":[0-9.]*' | head -1 | cut -d: -f2)
GTPS=$(echo "${RESP}" | grep -o '"predicted_per_second":[0-9.]*' | head -1 | cut -d: -f2)
GN=$(echo "${RESP}" | grep -o '"predicted_n":[0-9]*' | head -1 | cut -d: -f2)
VRAM=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
[ -z "${PN}" ] && PN=0
[ -z "${PTPS}" ] && PTPS=0
[ -z "${GTPS}" ] && GTPS=0
[ -z "${GN}" ] && GN=0

echo "--- 结果 ---"
echo "实际 prompt_n:         ${PN}"
echo "预填充速度 prompt_t/s:  ${PTPS}"
echo "预填充耗时 prompt_ms:   ${PMS}"
echo "生成速度 gen_t/s:       ${GTPS}"
echo "生成 token 数:          ${GN}"
echo "端到端耗时:             ${WALL_MS} ms"
echo "显存:                   ${VRAM} MiB"

# 写入 CSV 存档（短上下文基准与长上下文共用同一文件）
CSV="/root/autodl-tmp/bench.csv"
[ -f "${CSV}" ] || echo "label,run,prompt_tps,gen_tps,prompt_n,predicted_n,vram_mib" > "${CSV}"
echo "long_ctx_${LEVEL},1,${PTPS},${GTPS},${PN},${GN},${VRAM}" >> "${CSV}"
echo "已写入 ${CSV}"
echo "--- 模型输出（前 200 字符）---"
echo "${RESP}" | grep -o '"content":"[^"]*"' | head -1 | cut -c1-200
