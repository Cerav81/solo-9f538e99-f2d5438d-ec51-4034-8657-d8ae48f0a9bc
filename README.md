# 工件缺陷模型训练台

基于 FastAPI 的轮次式训练页面：内置带编号的工件样本（数值特征 + 标签），
两路并行读样本喂给同一个 NumPy 逻辑回归分类器；页面可启动训练轮次、
标记/取消剔除错标样本，并实时展示实训编号、更新步数、等待耗时与读文件次数。

## 运行方式（Docker Compose）

```bash
docker compose up --build
# 打开 http://localhost:8000
```

停止：`docker compose down`

本地无 Docker 时也可直接运行：

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python data/generate_samples.py   # 已随仓库附带 CSV，可跳过
uvicorn app.main:app --port 8000
```

## 数据

* `data/samples_part1.csv`、`data/samples_part2.csv`：两个分片，各 24 行，
  共 48 个编号样本（id 0–47，4 个数值特征 + 0/1 标签），其中 id
  3/11/27/35/42 是故意翻转的错标样本，供标记剔除演练。
* 由 `data/generate_samples.py` 生成（固定随机种子），Docker 构建时会重新生成。

## 训练语义（与需求逐条对应）

| 需求 | 实现 |
| --- | --- |
| 错标样本从下一轮剔除 | 开轮时对名单做快照；运行中新增标记不影响本轮，下一轮开轮生效 |
| 两路并行读样本 | 两个 reader 协程用 `asyncio.to_thread` 并行读取两个分片文件 |
| 同一个 NumPy 分类器 | `LogisticClassifier` 单例，跨轮保留权重/偏置，累计更新步数单调递增 |
| 尾批不足也更新 | 全部 reader 结束后，剩余不足一批的样本仍执行一次梯度更新 |
| 名单样本恰好训练一次 | reader 按开轮快照过滤；训练侧用 `_roster_seen` 校验并在重复时告警 |
| 名单为空暂停并提示 | 不启动任务、不读文件，状态置 `empty`，页面黄色提示 |
| 每轮重读样本文件 | 每轮重新 `open()` 两个分片，`file_reads` 每轮固定为 2 |
| 两路合计最多预读一批 | 合并队列 `maxsize=batch_size`，背压限制两路在队样本总量 |
| 可调读文件/单批训练延迟 | 页面与 `PUT /api/config` 可调 `read_delay`、`train_delay` |
| 页面指标 | 实训样本编号、本轮/累计更新步数、换轮到首批就绪等待(ms)、实际读文件次数 |

## HTTP 接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/state` | 全量状态（名单、标记、指标、权重） |
| POST | `/api/train/start` | 启动新一轮；空名单返回 empty 提示 |
| POST | `/api/mark` | `{"ids":[...]}` 标记剔除（下一轮生效） |
| POST | `/api/unmark` | 取消标记 |
| PUT | `/api/config` | 调 batch_size / read_delay / train_delay |
| POST | `/api/reset` | 清空标记并重置模型与轮次（运行中拒绝） |

## 测试

```bash
pip install -r requirements.txt
pytest -q                       # 15 个单元/接口测试
python tests/manual_e2e.py     # 对已启动服务做手动端到端演练（需先起 uvicorn）
```

覆盖：标记与读取交错、尾批不足、空名单暂停、跨轮权重沿用、每轮重读、
预读上限（队列插桩断言）、恰好一次、并发启动拒绝、参数校验、HTTP 全流程。
