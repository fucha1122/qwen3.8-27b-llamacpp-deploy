#!/usr/bin/env python3
"""远程执行 / 上传工具（经 SSH 通道，不依赖 SFTP）。

用法：
  python remote.py put <本地文件> <远程路径>
  python remote.py putdir <本地脚本目录> <远程目录>
  python remote.py run "<命令>"            # 实时流式输出

凭据来自 deliverables/.env（SSH 与 KEY），不回显。
"""
import os
import re
import sys
import base64
import select
import paramiko

HERE = os.path.dirname(os.path.abspath(__file__))


def _find_env():
    """按优先级查找凭据文件。

    查找顺序：
      1. 环境变量 QWEN38_ENV 指定的路径
      2. ~/.qwen38-deploy.env
      3. 从本脚本所在目录向上逐级找 .env（最多 6 级）

    开源使用时仓库里不会带 .env，需自行创建或设 QWEN38_ENV。
    """
    env_override = os.environ.get("QWEN38_ENV")
    if env_override and os.path.isfile(env_override):
        return os.path.abspath(env_override)

    home_env = os.path.expanduser("~/.qwen38-deploy.env")
    if os.path.isfile(home_env):
        return os.path.abspath(home_env)

    cur = HERE
    for _ in range(6):
        candidate = os.path.join(cur, ".env")
        if os.path.isfile(candidate):
            return os.path.abspath(candidate)
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent

    raise FileNotFoundError(
        f"未找到 .env（从 {HERE} 向上查找 6 级）。"
        "请创建含 SSH= 与 KEY= 两行的 .env，或设置 QWEN38_ENV 指向该文件。"
    )


ENV_PATH = _find_env()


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


def connect():
    ssh_cmd, key = load_env(ENV_PATH)
    m = re.search(r"-p\s+(\d+)\s+(\S+)@(\S+)", ssh_cmd)
    host, port, user = m.group(3), int(m.group(1)), m.group(2)
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(hostname=host, port=port, username=user, password=key,
              timeout=20, banner_timeout=20, auth_timeout=20,
              allow_agent=False, look_for_keys=False)
    return c


def exec_sync(client, cmd, timeout=300):
    """同步执行，返回 (rc, out, err)。"""
    _, stdout, stderr = client.exec_command(cmd, timeout=timeout)
    out = stdout.read().decode(errors="replace")
    err = stderr.read().decode(errors="replace")
    rc = stdout.channel.recv_exit_status()
    return rc, out, err


def run_stream(client, cmd):
    """实时输出远端命令结果。"""
    chan = client.get_transport().open_session()
    chan.exec_command(cmd)
    chan.settimeout(3600)
    while True:
        if chan.recv_ready():
            data = chan.recv(65536)
            if not data:
                break
            sys.stdout.buffer.write(data)
            sys.stdout.buffer.flush()
        elif chan.exit_status_ready():
            while chan.recv_ready():
                data = chan.recv(65536)
                sys.stdout.buffer.write(data)
                sys.stdout.buffer.flush()
            break
        else:
            select.select([chan], [], [], 0.3)
    rc = chan.recv_exit_status()
    chan.close()
    return rc


def put(client, local, remote):
    """经 base64 分块写入，绕开不可用的 SFTP 子系统。"""
    with open(local, "rb") as f:
        payload = base64.b64encode(f.read()).decode()

    rc, _, err = exec_sync(client, f": > {remote}.b64")
    if rc != 0:
        raise RuntimeError(f"无法创建临时文件 rc={rc}: {err[:200]}")

    CHUNK = 60000
    for i in range(0, len(payload), CHUNK):
        piece = payload[i:i + CHUNK]
        rc, _, err = exec_sync(client, f"printf '%s' '{piece}' >> {remote}.b64")
        if rc != 0:
            raise RuntimeError(f"分块写入失败 rc={rc}: {err[:200]}")

    rc, out, err = exec_sync(
        client,
        f"base64 -d {remote}.b64 > {remote} && rm -f {remote}.b64 && chmod +x {remote} && wc -c < {remote}"
    )
    if rc != 0:
        raise RuntimeError(f"解码失败 rc={rc}: {err[:300]}")
    print(f"[put] {os.path.basename(local)} -> {remote}  ({out.strip()} bytes)")


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    action = sys.argv[1]
    client = connect()
    try:
        if action == "put" and len(sys.argv) >= 4:
            put(client, sys.argv[2], sys.argv[3])
            return 0
        elif action == "putdir" and len(sys.argv) >= 4:
            local_dir, remote_dir = sys.argv[2], sys.argv[3]
            exec_sync(client, f"mkdir -p {remote_dir}")
            for name in sorted(os.listdir(local_dir)):
                lp = os.path.join(local_dir, name)
                if os.path.isfile(lp):
                    put(client, lp, f"{remote_dir}/{name}")
            return 0
        elif action == "run" and len(sys.argv) >= 3:
            rc = run_stream(client, sys.argv[2])
            print(f"\n[exit={rc}]")
            return rc
        else:
            print(__doc__)
            return 2
    finally:
        client.close()


if __name__ == "__main__":
    sys.exit(main())
