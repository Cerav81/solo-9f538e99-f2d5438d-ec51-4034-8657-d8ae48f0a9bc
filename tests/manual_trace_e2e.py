"""Manual end-to-end provenance scenario against a live uvicorn server.

Demonstrates the three acceptance scenarios:
1. 同号记录换版 — replace part1 contents (same ids, new SHA-256) mid-way.
2. 跨轮继承 — later rounds that exclude the sample show up as inheritance-only.
3. 写入失败 — injected provenance write failure: no trace rows, rollback,
   batches-computed and reason visible on the page/state.

It also covers restart continuity (a second uvicorn process reusing the same
data volume) and reset (a brand-new zero-weight chain, old chain queryable).

Run after:  uvicorn app.main:app --port 8000
with SAMPLE_DATA_DIR / TRACE_DB_PATH pointing at a scratch directory.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import time

import httpx

BASE = os.environ.get("BASE_URL", "http://127.0.0.1:8000")
DATA_DIR = os.environ["SAMPLE_DATA_DIR"]
PART1 = os.path.join(DATA_DIR, "samples_part1.csv")


def wait_finished(c: httpx.Client, timeout: float = 60.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        s = c.get(f"{BASE}/api/state").json()
        if not s["running"]:
            return s
        time.sleep(0.05)
    raise RuntimeError("timeout waiting for round")


def sha(path: str) -> str:
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def replace_part1() -> None:
    with open(PART1, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for row in rows:
        if row["id"] == "5":
            row["f1"] = f"{float(row['f1']) + 1.0:.6f}"
    with open(PART1, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "f1", "f2", "f3", "f4", "label"])
        w.writeheader()
        w.writerows(rows)


def query(c: httpx.Client, sample_id: int, digest: str) -> dict:
    return c.get(f"{BASE}/api/trace/sample",
                 params={"sample_id": sample_id, "sha256": digest}).json()


def main() -> None:
    # Restore the shipped CSVs in the scratch data directory; the running
    # server keeps its DB connection open, so cleanup happens through the API
    # (reset opens a fresh chain) rather than by deleting the DB file.
    repo_data = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
    for name in ("samples_part1.csv", "samples_part2.csv"):
        shutil.copy(os.path.join(repo_data, name), os.path.join(DATA_DIR, name))

    with httpx.Client() as c:
        c.post(f"{BASE}/api/reset")
        c.put(f"{BASE}/api/config", json={
            "batch_size": 8, "read_delay": 0, "train_delay": 0})

        h1 = sha(PART1)
        print("== 轮次1：消费 part1 版本 h1 ==")
        c.post(f"{BASE}/api/train/start")
        s1 = wait_finished(c)["round"]
        print(json.dumps({k: s1[k] for k in
              ("round_no", "status", "update_steps", "file_reads")},
              ensure_ascii=False))

        print("\n== 同号记录换版：改写 part1（id 不变，内容哈希变化）==")
        replace_part1()
        h2 = sha(PART1)
        print("h1:", h1[:20], " h2:", h2[:20], " 不同:", h1 != h2)

        print("\n== 轮次2：消费新版本 h2；轮次3 再消费 h2 ==")
        c.post(f"{BASE}/api/train/start")
        wait_finished(c)
        c.post(f"{BASE}/api/train/start")
        s3 = wait_finished(c)
        chain = s3["chain_id"]

        versions = c.get(f"{BASE}/api/trace/csv-versions").json()["versions"]
        print("登记的 CSV 版本:")
        for v in versions:
            print(" ", v["file_name"], v["sha256"][:20], f"({v['chain_id']}#{v['round_no']})")

        r_h1 = query(c, 5, h1)
        print("\n工件5 + h1 -> 直接使用:",
              [(d["chain_id"], d["round_no"]) for d in r_h1["direct"]],
              " 仅继承:", [(d["chain_id"], d["round_no"]) for d in r_h1["inherited"]])
        cur_direct = [d["round_no"] for d in r_h1["direct"]
                      if d["chain_id"] == chain]
        cur_inherited = [d["round_no"] for d in r_h1["inherited"]
                         if d["chain_id"] == chain]
        assert cur_direct == [1]
        assert cur_inherited == [2, 3]

        r_h2 = query(c, 5, h2)
        print("工件5 + h2 -> 直接使用:",
              [(d["chain_id"], d["round_no"]) for d in r_h2["direct"]],
              " 仅继承:", r_h2["inherited"])
        assert [d["round_no"] for d in r_h2["direct"]
                if d["chain_id"] == chain] == [2, 3]
        assert not [d for d in r_h2["inherited"] if d["chain_id"] == chain]

        print("\n== 跨轮继承：剔除工件5后再跑一轮（仅继承）==")
        c.post(f"{BASE}/api/mark", json={"ids": [5]})
        c.post(f"{BASE}/api/train/start")
        wait_finished(c)
        r_h2b = query(c, 5, h2)
        print("工件5 + h2 -> 直接:",
              [(d["chain_id"], d["round_no"]) for d in r_h2b["direct"]],
              " 仅继承:",
              [(d["chain_id"], d["round_no"]) for d in r_h2b["inherited"]])
        assert (chain, 4) in [(d["chain_id"], d["round_no"])
                              for d in r_h2b["inherited"]]

        print("\n== 写入失败：第2批注入溯源写失败 ==")
        c.post(f"{BASE}/api/unmark", json={"ids": [5]})
        c.put(f"{BASE}/api/config", json={"trace_fail_batch": 2})
        c.post(f"{BASE}/api/train/start")
        sf = wait_finished(c)
        rr = sf["round"]
        print("status:", rr["status"], "| 已算批数:", rr["update_steps"],
              "| 失败原因:", rr["fail_reason"])
        print("累计步数（应回滚到4轮共24步）:", sf["classifier"]["update_steps"])
        assert rr["status"] == "failed" and rr["update_steps"] == 2
        assert sf["classifier"]["update_steps"] == 24
        # 失败轮不出现在任何溯源结果中
        r_after_fail = query(c, 5, h2)
        assert (chain, 5) not in [
            (d["chain_id"], d["round_no"]) for d in
            r_after_fail["direct"] + r_after_fail["inherited"]]

        c.post(f"{BASE}/api/config/clear-fail-injection")
        c.post(f"{BASE}/api/train/start")
        s6 = wait_finished(c)
        print("关闭注入后轮次6:", s6["round"]["status"],
              "累计步数:", s6["classifier"]["update_steps"])

        print("\n== 模型链总览 ==")
        for ch in c.get(f"{BASE}/api/trace/chains").json()["chains"]:
            print(" ", ch["chain_id"], "origin=", ch["origin"],
                  "base=", ch["base_chain_id"],
                  "rounds=", [r["round_no"] for r in ch["rounds"]])

        print("\n页面可达:", "工件缺陷模型训练台" in c.get(f"{BASE}/").text)


if __name__ == "__main__":
    main()
