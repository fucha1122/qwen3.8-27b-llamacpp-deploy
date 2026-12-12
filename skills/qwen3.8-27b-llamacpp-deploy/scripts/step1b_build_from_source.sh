#!/bin/bash
# Step 1b: 从源码编译 llama.cpp（预编译包因 glibc 版本不兼容不可用时的路径）
# 适用：系统 glibc < 2.38（llama.cpp 官方包在 Ubuntu 24.04 上构建）
# 用法：bash step1b_build_from_source.sh [版本tag, 默认 b13171]
#
# ⚠ 实测说明（2026-12，AutoDL RTX 4090D 环境）：
#   本脚本的「自动下载源码」环节在该环境**全部失败**——ghfast 返回 403、
#   gh-proxy 在 35.4MB 处截断、ghproxy.net 超时、github.moeyy.xyz SSL 重置、
#   codeload 直连 110 秒仅 1.6MB。若你也遇到同样情况，请走**离线搬运**：
#     1) 本地（有代理）下载：curl -x http://127.0.0.1:<代理端口> -fL -o llama.tar.gz \
#          https://github.com/ggml-org/llama.cpp/archive/refs/tags/b13171.tar.gz
#     2) gzip -t llama.tar.gz   # 校验，完整包应约 40689219 字节
#     3) python remote.py put llama.tar.gz /root/autodl-tmp/llama_full.tar.gz
#     4) 手工解压后按 SKILL.md「路径 B」执行 cmake + build
#   实测本地走代理 10.2 MB/s、4 秒下完；服务器直连 110 秒仅 1.6MB。
# ============================================================
set -u

VERSION="${1:-b13171}"
WORK_DIR="/root/autodl-tmp"
SRC_DIR="${WORK_DIR}/llama.cpp-src"
INSTALL_DIR="${WORK_DIR}/llama.cpp"
JOBS="${JOBS:-$(nproc)}"
# 限制并行度，避免 128 核全开导致内存/IO 争抢
[ "${JOBS}" -gt 64 ] && JOBS=64

echo "=========================================="
echo " Step 1b: 源码编译 llama.cpp ${VERSION}"
echo " 并行度: ${JOBS}"
echo " 开始时间: $(date '+%F %T')"
echo "=========================================="

# ---------- 1. 下载源码 ----------
echo
echo "[1/4] 获取源码 ${VERSION}"
mkdir -p "${WORK_DIR}"
cd "${WORK_DIR}" || exit 1

TARBALL="llama.cpp-${VERSION}.tar.gz"
if [ -d "${SRC_DIR}/llama.cpp-${VERSION}" ]; then
    echo "  源码已存在，跳过下载"
else
    MIRRORS=(
        "https://ghfast.top/https://github.com/ggml-org/llama.cpp/archive/refs/tags/${VERSION}.tar.gz"
        "https://gh-proxy.com/https://github.com/ggml-org/llama.cpp/archive/refs/tags/${VERSION}.tar.gz"
        "https://github.com/ggml-org/llama.cpp/archive/refs/tags/${VERSION}.tar.gz"
    )
    GOT=0
    for u in "${MIRRORS[@]}"; do
        echo "  尝试: ${u:0:80}..."
        if curl -fL --retry 2 --connect-timeout 15 --max-time 900 -o "${TARBALL}" "${u}"; then
            # 用 gzip -t 校验，不要用 tar -tzf：
            # tar -tzf 对尾部截断的包也返回非 0，但包体往往仍可用，
            # 会导致误判「下载失败」并反复重试（实测踩过）。
            if gzip -t "${TARBALL}" >/dev/null 2>&1; then
                SZ=$(stat -c%s "${TARBALL}" 2>/dev/null || echo 0)
                # 完整包约 40.7MB，低于 35MB 基本可断定截断
                if [ "${SZ}" -lt 35000000 ]; then
                    echo "  [WARN] 包仅 ${SZ} 字节（完整约 40689219），疑似截断，换下一个源"
                else
                    GOT=1
                    echo "  [OK] $(du -h "${TARBALL}" | cut -f1) (${SZ} 字节)"
                    break
                fi
            else
                echo "  [WARN] gzip 校验失败，包已截断"
            fi
        fi
        rm -f "${TARBALL}"
    done
    [ "${GOT}" = "0" ] && { echo "  [FAIL] 源码下载失败"; exit 1; }

    mkdir -p "${SRC_DIR}"
    tar -xzf "${TARBALL}" -C "${SRC_DIR}" || { echo "  [FAIL] 解压失败"; exit 1; }
    echo "  [OK] 解压到 ${SRC_DIR}/llama.cpp-${VERSION}"
fi

SRC="${SRC_DIR}/llama.cpp-${VERSION}"
[ -d "${SRC}" ] || { echo "  [FAIL] 源码目录不存在: ${SRC}"; exit 1; }

# ---------- 2. 配置 ----------
echo
echo "[2/4] CMake 配置（CUDA 开启，目标架构 89 = Ada/4090D）"
cd "${SRC}" || exit 1
export PATH="/usr/local/cuda/bin:${PATH}"
cmake -B build \
    -DGGML_CUDA=ON \
    -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_CURL=OFF \
    -DCMAKE_CUDA_ARCHITECTURES=89 \
    -DGGML_NATIVE=OFF \
    2>&1 | tail -25
[ -f build/CMakeCache.txt ] || { echo "  [FAIL] CMake 配置失败"; exit 1; }
echo "  [OK] 配置完成"

# ---------- 3. 编译 ----------
echo
echo "[3/4] 编译（-j ${JOBS}，预计 5-15 分钟）"
BUILD_START=$(date +%s)
cmake --build build --config Release -j "${JOBS}" 2>&1 | tail -40
BUILD_RC=${PIPESTATUS[0]}
BUILD_END=$(date +%s)
echo "  编译耗时: $(( (BUILD_END - BUILD_START) / 60 )) 分 $(( (BUILD_END - BUILD_START) % 60 )) 秒"
[ "${BUILD_RC}" != "0" ] && { echo "  [FAIL] 编译失败 rc=${BUILD_RC}"; exit 1; }

# ---------- 4. 安装与验证 ----------
echo
echo "[4/4] 收集二进制并验证"
mkdir -p "${INSTALL_DIR}/bin"
cp -f build/bin/llama-cli build/bin/llama-server build/bin/llama-bench "${INSTALL_DIR}/bin/" 2>/dev/null
cp -f build/bin/*.so* "${INSTALL_DIR}/bin/" 2>/dev/null || true
ls -lh "${INSTALL_DIR}/bin/" | head -10

echo
echo "  实际执行 llama-cli --version（注意：不能用管道判断退出码）"
"${INSTALL_DIR}/bin/llama-cli" --version > /tmp/cli_ver.txt 2>&1
RC=$?
cat /tmp/cli_ver.txt | head -10
if [ "${RC}" = "0" ]; then
    echo "  [OK] llama.cpp 可执行"
else
    echo "  [FAIL] llama.cpp 退出码 ${RC}，依赖检查："
    ldd "${INSTALL_DIR}/bin/llama-cli" 2>/dev/null | grep -i "not found" || echo "    (无缺失库)"
    exit 1
fi

echo
echo "export PATH=${INSTALL_DIR}/bin:\$PATH" >> ~/.bashrc
echo "export LD_LIBRARY_PATH=${INSTALL_DIR}/bin:\${LD_LIBRARY_PATH:-}" >> ~/.bashrc

echo
echo "=========================================="
echo " Step 1b 完成 $(date '+%F %T')"
echo " 二进制: ${INSTALL_DIR}/bin"
echo "=========================================="
