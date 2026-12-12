#!/usr/bin/env python3
"""连接测试：解析 .env 中的 SSH/KEY，尝试多种 KEY 形态登录，成功后跑 nvidia-smi。

安全约定：不回显任何凭据值，只报告变体名称与成功/失败。
"""
import re
import sys
import os
import paramiko

ENV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".env")


def _resolve_env():
    """复用 remote.py 的凭据查找逻辑，避免两处维护。"""
    try:
        import remote
        return remote.ENV_PATH
    except Exception:
        return ENV_PATH


def load_env(path):
    with open(path, encoding="utf-8", errors="ignore") as f:
        raw = f.read()
    ssh_cmd = key = ""
    for line in raw.splitlines():
        line = line.rstrip("\r")
        if line.startswith("SSH="):
            ssh_cmd = line[4:].strip().strip('"').strip("'")
        elif line.startswith("KEY="):
            key = line[4:].strip().strip('"').strip("'")
    return ssh_cmd, key


def parse_ssh(cmd):
    m = re.search(r"-p\s+(\d+)\s+(\S+)@(\S+)", cmd)
    if not m:
        raise ValueError(f"无法从 SSHH 命令解析 host/port/user，原始结构长度={len(cmd)}")
    return m.group(3), int(m.group(1)), m.group(2)   # host, port, user


def main():
    ssh_cmd, key = load_env(ENV_PATH)
    host, port, user = parse_ssh(ssh_cmd)
    print(f"目标: {user}@{host}:{port}")
    print(f"KEY 长度: {len(key)}, 逗号数: {key.count(',')}")
    print()

    # 候选密码形态（去重保序）
    candidates = []
    for name, pw in [
        ("raw", key),
        ("strip_leading_commas", key.lstrip(",")),
        ("remove_all_commas", key.replace(",", "")),
        ("strip_trailing_commas", key.rstrip(",")),
        ("last_segment", key.split(",")[-1] if "," in key else key),
        ("first_nonempty_segment", next((s for s in key.split(",") if s), key)),
    ]:
        if pw and all(pw != c[1] for c in candidates):
            candidates.append((name, pw))

    for name, pw in candidates:
        client = paramiko.SSHClient()
        client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        try:
            client.connect(
                hostname=host, port=port, username=user, password=pw,
                timeout=20, banner_timeout=20, auth_timeout=20,
                allow_agent=False, look_for_keys=False,
            )
            print(f"[SUCCESS] 变体 = {name} (长度 {len(pw)})")
            cmd = (
                "echo '--- host ---'; hostname; "
                "echo '--- gpu ---'; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; "
                "echo '--- cuda ---'; nvidia-smi | grep -oP 'CUDA Version:\\s*\\K[0-9.]+'; "
                "echo '--- disk ---'; df -h /root /root/autodl-tmp 2>/dev/null | tail -3; "
                "echo '--- mem ---'; free -g | head -2"
            )
            _, stdout, stderr = client.exec_command(cmd, timeout=30)
            print(stdout.read().decode(errors="replace"))
            err = stderr.read().decode(errors="replace").strip()
            if err:
                print("[stderr]", err[:300])
            client.close()
            # 把可用形态写到一个不含密码的标记文件，供后续脚本读取形态名
            with open(os.path.join(os.path.dirname(__file__), ".key_variant"), "w") as f:
                f.write(name)
            return 0
        except paramiko.AuthenticationException:
            print(f"[FAIL] 变体 {name}: 认证失败（密码不对）")
        except Exception as e:
            print(f"[FAIL] 变体 {name}: {type(e).__name__}: {str(e)[:120]}")
        finally:
            try:
                client.close()
            except Exception:
                pass

    print()
    print("所有 KEY 形态均登录失败。")
    print("请确认 .env 中 KEY 的准确内容（AutoDL 控制台「SSH 登录」里的密码，通常 12-16 位、不含逗号）。")
    return 1


if __name__ == "__main__":
    sys.exit(main())
