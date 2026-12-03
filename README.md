# 工件缺陷模型训练台

基于 FastAPI 的轮次式训练页面：内置带编号的工件样本（数值特征 + 标签），
两路并行读样本喂给同一个 NumPy 逻辑回归分类器；页面可启动训练轮次、
标记/取消剔除错标样本，并实时展示实训编号、更新步数、等待耗时与读文件次数。

质检员可在同一页面做**工件溯源**：选择实际读过的 CSV 版本（内容 SHA-256）
并填写工件编号，查出实际用过该记录的模型轮次（直接使用）以及继承过这些
权重的后续轮次（仅继承），用于判断哪些模型需要重验。

## 运行方式（Docker Compose）

```bash
docker compose up --build
# 打开 http://localhost:8000
```

停止：`docker compose down`。溯源库与 CSV 位于命名卷 `trainer-data`
（挂载到容器 `/app/data`），`down` 后数据仍在；要彻底清空用
`docker compose down -v`。

本地无 Docker 时也可直接运行：

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python data/generate_samples.py   # 已随仓库附带 CSV，可跳过
uvicorn app.main:app --port 8000
# 溯源库默认落在 data/traceability.db，可用 TRACE_DB_PATH 覆盖
```

## 数据

* `data/samples_part1.csv`、`data/samples_part2.csv`：两个分片，各 24 行，
  共 48 个编号样本（id 0–47，4 个数值特征 + 0/1 标签），其中 id
  3/11/27/35/42 是故意翻转的错标样本，供标记剔除演练。
* 由 `data/generate_samples.py` 生成（固定随机种子），Docker 构建时会重新生成。
* `data/traceability.db`：SQLite 溯源库（运行后生成，已在 `.gitignore` 忽略）。

## 溯源与模型链语义（与需求逐条对应）

| 需求 | 实现 |
| --- | --- |
| CSV 版本以实际读入内容的 SHA-256 为准 | 每次读分片先按原始字节算 SHA-256，再解析；同文件名换内容即产生新版本 |
| 只登记完成模型更新的样本 | 每批梯度更新成功后才写 `sample_records`，一条样本对应一次实际训练 |
| 溯源齐全才算一轮成功 | 轮次头、分片版本、各批样本记录、轮次收尾全部落盘才置 `finished` |
| 查已成功轮次无需等当前轮结束 | 查询只 JOIN `status='finished'` 的轮次，运行中轮的半成品记录不可见 |
| 区分直接使用与仅继承 | 直接=该轮样本记录命中 (工件,版本)；仅继承=同链其后轮次 + 重启后继链的轮次 |
| 重置/重启开新链，旧链留本地卷仍可查 | 每条链落 `chains` 表；reset 开零权重链，restart 开基于上次成功轮的链 |
| 重开沿用最后一次成功的权重/偏置/步数 | 启动时取最近 `finished` 轮恢复分类器；链内无成功轮则从零初值开始 |
| 写入失败本轮不进溯源结果 | 回滚该轮全部溯源行，模型恢复到开轮前，页面显示已算批数与失败原因 |

### 模型链（chain）

* **boot**：进程首次启动、库中无成功轮时，从零权重建立 `chain-N`。
* **reset**：页面"重置全部状态"从零权重建立新链，`base_chain_id` 为空，
  因此重置链不继承旧链权重；旧链记录保留可查。
* **restart**：进程重启且库中存在成功轮时，恢复最近一次成功轮的
  权重/偏置/步数建立新链，`base_chain_id` 指向来源链；溯源查询会沿
  `base_chain_id` 把后继链的轮次计为"仅继承"。

### 写入失败演示

页面"溯源写入失败注入：第 N 批失败"填批数（或 `PUT /api/config` 传
`trace_fail_batch`），下一轮训练到该批时模拟落盘失败：轮次置 `failed`、
溯源行全部回滚、模型回滚到开轮前，消息区显示"已算批数 + 失败原因"。
点"关闭注入"（或 `POST /api/config/clear-fail-injection`）后下一轮恢复正常。

## 训练语义（原有）

| 需求 | 实现 |
| --- | --- |
| 错标样本从下一轮剔除 | 开轮时对名单做快照；运行中新增标记不影响本轮，下一轮开轮生效 |
| 两路并行读样本 | 两个 reader 协程用 `asyncio.to_thread` 并行读取两个分片文件 |
| 同一个 NumPy 分类器 | `LogisticClassifier` 单例，跨轮保留权重/偏置，累计更新步数单调递增 |
| 尾批不足也更新 | 全部 reader 结束后，剩余不足一批的样本仍执行一次梯度更新 |
| 名单样本恰好训练一次 | reader 按开轮快照过滤；训练侧用 `_roster_seen` 校验并在重复时告警 |
| 名单为空暂停并提示 | 不启动任务、不读文件、不写溯源，状态置 `empty`，页面黄色提示 |
| 每轮重读样本文件 | 每轮重新 `open()` 两个分片，`file_reads` 每轮固定为 2 |
| 两路合计最多预读一批 | 合并队列 `maxsize=batch_size`，背压限制两路在队样本总量 |
| 可调读文件/单批训练延迟 | 页面与 `PUT /api/config` 可调 `read_delay`、`train_delay` |
| 页面指标 | 实训编号、本轮/累计步数、首批等待(ms)、读文件次数、模型链、失败原因 |

## HTTP 接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/state` | 全量状态（链、名单、标记、指标、权重） |
| POST | `/api/train/start` | 启动新一轮；空名单返回 empty 提示 |
| POST | `/api/mark` | `{"ids":[...]}` 标记剔除（下一轮生效） |
| POST | `/api/unmark` | 取消标记 |
| PUT | `/api/config` | 调 batch_size / read_delay / train_delay / trace_fail_batch |
| POST | `/api/config/clear-fail-injection` | 关闭写入失败注入 |
| POST | `/api/reset` | 清空标记并从零权重开新链（运行中拒绝） |
| GET | `/api/trace/csv-versions` | 成功轮读过的 CSV 版本（文件名 + SHA-256 + 首见轮次） |
| GET | `/api/trace/chains` | 本地卷中的全部模型链及其成功轮次 |
| GET | `/api/trace/sample?sample_id=&sha256=` | 直接使用 / 仅继承轮次 |

## 测试

```bash
pip install -r requirements.txt
pytest -q                       # 27 个单元/接口测试
python tests/manual_e2e.py     # 原有训练流程演练（需先起 uvicorn）
python tests/manual_trace_e2e.py  # 溯源三场景+重启/重置演练（需先起 uvicorn）
```

覆盖：标记与读取交错、尾批不足、空名单暂停、跨轮权重沿用、每轮重读、
预读上限、恰好一次、并发启动拒绝、参数校验、HTTP 全流程，以及
**同号记录换版、直接/仅继承区分、写入失败回滚、重启沿用、重置新链、
运行中轮次不可查**。
