"""Manual end-to-end scenario run against a live uvicorn server."""

import json
import time

import httpx

BASE = "http://127.0.0.1:8000"


def wait_finished(c: httpx.Client, timeout: float = 30.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        s = c.get(f"{BASE}/api/state").json()
        if not s["running"]:
            return s
        time.sleep(0.05)
    raise RuntimeError("timeout")


def main() -> None:
    with httpx.Client() as c:
        c.post(f"{BASE}/api/reset")
        c.put(f"{BASE}/api/config", json={
            "batch_size": 10, "read_delay": 0.3, "train_delay": 0.15})

        print("== 第1轮：48 样本，batch=10 -> 尾批 8 个 ==")
        c.post(f"{BASE}/api/train/start")
        # 在读取进行中标记样本（标记与读取交错）
        time.sleep(0.1)
        r = c.post(f"{BASE}/api/mark", json={"ids": [3, 35]}).json()
        print("读取中标记:", r["marked_ids"])
        s1 = wait_finished(c)["round"]
        print(json.dumps({k: s1[k] for k in
              ("round_no", "status", "update_steps", "file_reads",
               "first_batch_wait_ms", "last_loss", "last_accuracy")},
              ensure_ascii=False))
        print("本轮实训数:", len(s1["trained_ids"]),
              "含3/35:", 3 in s1["trained_ids"], 35 in s1["trained_ids"])

        print("\n== 第2轮：3/35 应被剔除，权重沿用 ==")
        c.post(f"{BASE}/api/train/start")
        s2 = wait_finished(c)
        r2 = s2["round"]
        print(json.dumps({k: r2[k] for k in
              ("round_no", "status", "update_steps", "file_reads",
               "first_batch_wait_ms")}, ensure_ascii=False))
        print("本轮实训数:", len(r2["trained_ids"]),
              "含3/35:", 3 in r2["trained_ids"], 35 in r2["trained_ids"])
        print("累计步数:", s2["classifier"]["update_steps"],
              "权重前2位:", s2["classifier"]["weights"][:2])

        print("\n== 第3轮：标记全部样本 -> 空名单暂停 ==")
        c.post(f"{BASE}/api/mark", json={"ids": s2["all_sample_ids"]})
        r3 = c.post(f"{BASE}/api/train/start").json()["round"]
        print("status:", r3["status"], "| message:", r3["message"],
              "| file_reads:", r3["file_reads"])

        print("\n== 页面可达性 ==")
        page = c.get(f"{BASE}/").text
        print("index.html 含标题:", "工件缺陷模型训练台" in page)


if __name__ == "__main__":
    main()
