#!/bin/bash
# 手动编译 llama.cpp（源码已解压到 /root/autodl-tmp/llama.cpp-src/llama.cpp-b13171）
set -u
SRC="/root/autodl-tmp/llama.cpp-src/llama.cpp-b13171"
OUT="/root/autodl-tmp/llama.cpp/bin"

cd "${SRC}" || { echo "源码目录不存在: ${SRC}"; exit 1; }
export PATH="/usr/local/cuda/bin:${PATH}"

echo "[$(date '+%T')] cmake 配置开始"
cmake -B build \
    -DGGML_CUDA=ON \
    -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_CURL=OFF \
    -DCMAKE_CUDA_ARCHITECTURES=89 \
    2>&1 | tail -15

if [ ! -f build/CMakeCache.txt ]; then
    echo "[$(date '+%T')] [FAIL] cmake 配置失败"
    exit 1
fi
echo "[$(date '+%T')] [OK] cmake 配置完成"

echo "[$(date '+%T')] 编译开始 (-j 64)"
BUILD_T0=$(date +%s)
cmake --build build --config Release -j 64 2>&1 | tail -40
RC=${PIPESTATUS[0]}
BUILD_T1=$(date +%s)
echo "[$(date '+%T')] 编译结束 rc=${RC} 耗时 $(( (BUILD_T1-BUILD_T0)/60 ))分$(( (BUILD_T1-BUILD_T0)%60 ))秒"

if [ "${RC}" != "0" ]; then
    echo "[FAIL] 编译失败"
    exit 1
fi

mkdir -p "${OUT}"
cp -f build/bin/llama-cli build/bin/llama-server build/bin/llama-bench "${OUT}/" 2>/dev/null
cp -f build/bin/*.so* "${OUT}/" 2>/dev/null || true

echo "[$(date '+%T')] 产物:"
ls -lh "${OUT}/" | head -12

echo
echo "=== 实际验证 llama-cli --version ==="
"${OUT}/llama-cli" --version > /tmp/cli_v.txt 2>&1
VER_RC=$?
head -8 /tmp/cli_v.txt
if [ "${VER_RC}" = "0" ]; then
    echo "[OK] llama-cli 可执行"
    echo "BUILD_FINISHED_OK"
else
    echo "[FAIL] 退出码 ${VER_RC}，缺失库："
    ldd "${OUT}/llama-cli" 2>/dev/null | grep -i "not found" || echo "  (无)"
    echo "BUILD_FINISHED_FAIL"
fi
