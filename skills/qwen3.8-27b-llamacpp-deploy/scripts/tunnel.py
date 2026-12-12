#!/usr/bin/env python3
"""本地端口转发：127.0.0.1:16006 -> 远端 127.0.0.1:6006

用途：AutoDL 个人用户无法直接暴露公网 URL 时，用 SSH 隧道把远端服务映射到本地，
从而验证「外部机器能调用该模型服务」。

用法：python tunnel.py            # 前台运行，Ctrl-C 停止
      python tunnel.py --once     # 起隧道后自检一次并退出
"""
import socket
import select
import threading
import sys
import time
import remote

REMOTE_HOST = ("127.0.0.1", 6006)
LOCAL_ADDR = ("127.0.0.1", 16006)


def pipe(src, dst):
    try:
        while True:
            r, _, _ = select.select([src], [], [], 1)
            if src in r:
                data = src.recv(8192)
                if not data:
                    break
                dst.send(data)
    except Exception:
        pass
    finally:
        for s in (dst, src):
            try:
                s.close()
            except Exception:
                pass


def main():
    client = remote.connect()
    transport = client.get_transport()
    print(f"SSH 已连接，建立隧道 {LOCAL_ADDR[0]}:{LOCAL_ADDR[1]} -> {REMOTE_HOST[0]}:{REMOTE_HOST[1]}")

    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(LOCAL_ADDR)
    srv.listen(10)
    print("隧道就绪（Ctrl-C 停止）")

    def acceptor():
        while True:
            conn, addr = srv.accept()
            try:
                chan = transport.open_channel(
                    "direct-tcpip", REMOTE_HOST, conn.getpeername()
                )
            except Exception as e:
                print(f"打开通道失败: {e}")
                conn.close()
                continue
            threading.Thread(target=pipe, args=(conn, chan), daemon=True).start()
            threading.Thread(target=pipe, args=(chan, conn), daemon=True).start()

    threading.Thread(target=acceptor, daemon=True).start()

    if "--once" in sys.argv:
        time.sleep(1)
        import urllib.request, json
        try:
            with urllib.request.urlopen("http://127.0.0.1:16006/health", timeout=10) as r:
                print(f"[自检] health -> HTTP {r.status}")
            body = json.dumps({
                "model": "qwen3.8-27b",
                "messages": [{"role": "user", "content": "用一句话说明你是什么模型"}],
                "max_tokens": 80,
                "temperature": 0.7,
                "chat_template_kwargs": {"enable_thinking": False},
            }).encode()
            req = urllib.request.Request(
                "http://127.0.0.1:16006/v1/chat/completions",
                data=body, headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=180) as r:
                d = json.loads(r.read().decode())
            print("[自检] 调用成功")
            print("   content:", d["choices"][0]["message"]["content"][:200])
            print("   tokens: ", d.get("usage"))
            print("   timings:", {k: round(v, 1) for k, v in d.get("timings", {}).items()
                                  if isinstance(v, (int, float))})
        except Exception as e:
            print(f"[自检] 失败: {type(e).__name__}: {e}")
        finally:
            client.close()
        return

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n关闭隧道")
        client.close()


if __name__ == "__main__":
    main()
