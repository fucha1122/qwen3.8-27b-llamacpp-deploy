#!/bin/bash
# Step 1: 安装 llama.cpp（预编译包，无需编译）
# 依据：llama.cpp b13171 官方 release 提供 ubuntu-cuda-12.8 / cuda-13.5 预编译包
# 用法：bash step1_install_llamacpp.sh [cuda-12.8|cuda-13.5]
set -u

VERSION="b13171"
PKG_TYPE="${1:-cuda-12.8}"
WORK_DIR="/root/autodl-tmp"
INSTALL_DIR="${WORK_DIR}/llama.cpp"
BASE_URL="https://github.com/ggml-org/llama.cpp/releases/download/${VERSION}"

MAIN_PKG="llama-${VERSION}-bin-ubuntu-${PKG_TYPE}-x64.tar.gz"
CUDART_PKG="cudart-llama-${VERSION}-bin-ubuntu-${PKG_TYPE}-x64.tar.gz"

# 下载加速前缀（按顺序尝试，失败自动切换）
MIRRORS=(
    ""
    "https://ghfast.top/"
    "https://gh-proxy.com/"
)

echo "=========================================="
echo " Step 1: 安装 llama.cpp ${VERSION} (${PKG_TYPE})"
echo "=========================================="

mkdir -p "${WORK_DIR}" "${INSTALL_DIR}"

# ---------- 通用下载函数：多镜像回退 ----------
download() {
    local url_path="$1" out="$2"
    if [ -f "${out}" ] && [ -s "${out}" ]; then
        echo "  已存在，跳过: $(basename "${out}")"
        return 0
    fi
    for m in "${MIRRORS[@]}"; do
        local full="${m}${url_path}"
        echo "  尝试: ${full}"
        if curl -fL --retry 2 --connect-timeout 15 --max-time 1800 \
                -o "${out}.part" "${full}" 2>/dev/null; then
            if [ -s "${out}.part" ]; then
                mv "${out}.part" "${out}"
                echo "  [OK] $(basename "${out}") ($(du -h "${out}" | cut -f1))"
                return 0
            fi
        fi
        rm -f "${out}.part"
    done
    echo "  [FAIL] 所有镜像均失败: $(basename "${out}")"
    return 1
}

# ---------- 1. 下载主程序 ----------
echo
echo "[1/4] 下载 llama.cpp 主程序 (~220 MB)"
if ! download "${BASE_URL}/${MAIN_PKG}" "${INSTALL_DIR}/${MAIN_PKG}"; then
    echo
    echo "  下载失败。请检查："
    echo "    1) AutoDL 控制台 -> 开启「学术资源加速」后重试"
    echo "    2) 或手动下载后上传到 ${INSTALL_DIR}/"
    echo "    URL: ${BASE_URL}/${MAIN_PKG}"
    exit 1
fi

# ---------- 2. 下载 CUDA runtime（部分环境需要） ----------
echo
echo "[2/4] 下载 CUDA runtime (~567 MB，可跳过)"
if ! download "${BASE_URL}/${CUDART_PKG}" "${INSTALL_DIR}/${CUDART_PKG}"; then
    echo "  [WARN] CUDA runtime 未下载成功；若系统已有 CUDA ${PKG_TYPE#cuda-} 运行时则不影响"
fi

# ---------- 3. 解压 ----------
echo
echo "[3/4] 解压"
cd "${INSTALL_DIR}" || exit 1
for f in "${MAIN_PKG}" "${CUDART_PKG}"; do
    if [ -f "${f}" ]; then
        echo "  解压 ${f}"
        tar -xzf "${f}" || { echo "  [FAIL] 解压失败"; exit 1; }
    fi
done
echo "  [OK] 解压完成"

# ---------- 4. 验证 ----------
echo
echo "[4/4] 验证二进制"
LLAMA_CLI=$(find "${INSTALL_DIR}" -maxdepth 3 -name "llama-cli" -type f | head -1)
if [ -z "${LLAMA_CLI}" ]; then
    echo "  [FAIL] 未找到 llama-cli，目录结构异常"
    find "${INSTALL_DIR}" -maxdepth 3 -type f -name "llama*" | head -20
    exit 1
fi
BIN_DIR=$(dirname "${LLAMA_CLI}")
echo "  二进制目录: ${BIN_DIR}"

# 加入 PATH（当前会话 + 持久化）
export PATH="${BIN_DIR}:${PATH}"
export LD_LIBRARY_PATH="${BIN_DIR}:${LD_LIBRARY_PATH:-}"
grep -q "llama.cpp" ~/.bashrc 2>/dev/null || {
    echo "export PATH=${BIN_DIR}:\$PATH" >> ~/.bashrc
    echo "export LD_LIBRARY_PATH=${BIN_DIR}:\${LD_LIBRARY_PATH:-}" >> ~/.bashrc
}

# 实际跑一次版本检查（真正取 llama-cli 自己的退出码，不走管道）
echo
echo "  执行 llama-cli --version:"
"${LLAMA_CLI}" --version > /tmp/llama_ver.txt 2>&1
VER_RC=$?
head -10 /tmp/llama_ver.txt

if [ "${VER_RC}" = "0" ]; then
    echo "  [OK] llama.cpp 可执行"
else
    echo "  [FAIL] llama.cpp 退出码 ${VER_RC}"
    if grep -qE 'GLIBC_2\.(3[89]|[4-9][0-9])|GLIBCXX_3\.4\.(3[2-9]|[4-9][0-9])' /tmp/llama_ver.txt 2>/dev/null; then
        echo "  原因: 系统 glibc/libstdc++ 版本低于预编译包要求"
        echo "        $(ldd --version 2>/dev/null | head -1)"
        echo "  改用: bash step1b_build_from_source.sh"
        exit 2
    fi
    echo "  排查: ldd ${LLAMA_CLI} | grep -i 'not found'"
    ldd "${LLAMA_CLI}" 2>/dev/null | grep -i "not found" || true
    exit 1
fi

echo
echo "=========================================="
echo " Step 1 完成"
echo " 二进制目录: ${BIN_DIR}"
echo " 后续步骤使用: export PATH=${BIN_DIR}:\$PATH"
echo "=========================================="
