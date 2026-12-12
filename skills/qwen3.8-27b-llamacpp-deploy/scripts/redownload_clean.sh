#!/bin/bash
# 干净重下模型（不续传，避免跨源拼接损坏）
set -u
DIR="/root/autodl-tmp/models/Qwen3.8-27B"
FILE="Qwen3.8-27B-UD-Q4_K_M.gguf"
URL="https://modelscope.cn/models/unsloth/Qwen3.8-27B-GGUF/resolve/master/${FILE}"
EXPECT=16564259744

pkill -f "llama-server" 2>/dev/null || true
sleep 1

cd "${DIR}" || exit 1
if [ -f "${FILE}" ]; then
    echo "删除旧文件 $(stat -c%s "${FILE}") 字节"
    rm -f "${FILE}"
fi

echo "开始干净下载（不续传）"
nohup curl -fL -o "${FILE}" "${URL}" > /root/autodl-tmp/dl_clean.log 2>&1 &
echo "PID=$!"

sleep 15
SZ=$(stat -c%s "${FILE}" 2>/dev/null || echo 0)
echo "15 秒后: ${SZ} 字节 ($(numfmt --to=iec "${SZ}" 2>/dev/null || echo "${SZ}"))"
echo "预期:   ${EXPECT} 字节"
