# CTU 与机械臂分拣碰撞问题 — 修复说明

**文档版本**：2026-05-21  
**涉及程序**：机械臂上位机与 CTU 通信模块  
**主要修改文件**：`ctu_conn.py`（对照旧版见 `ctu_old.py`）  
**运行方式**：由 `RunGraspd.service` 系统服务启动 `ctu_conn.py`

---

## 一、问题现象

现场反馈：**CTU 收到机械臂上报的「分拣完成」（`GRASP_OVER`）之后，机械臂仍会再次运动进行抓取，与正在移动的小车/货叉发生碰撞。**

该问题在部分现场复现，与网络重试、指令时序及机械臂归位时机有关，并非单一硬件故障。

---

## 二、原因分析（代码层面）

经对通信流程与旧版 `ctu_old.py` 对照分析，归纳以下主要原因：

### 2.1 监听线程被长时间阻塞（最主要）

| 旧版行为 | 后果 |
|----------|------|
| 收到 `CTU_GRASP_START` 后，在 **TCP 监听线程内同步执行** 整轮 `go_grasp()`（耗时数十秒） | 监听线程无法继续 `recv()` |
| CTU 若因超时重发 `CTU_GRASP_START`，指令积压在 TCP 缓冲区 | 本轮抓取结束、已发送 `GRASP_OVER` 后，监听线程立刻处理缓冲区中的 **旧指令** |
| 此时 `grasp_running_flag` 已清零 | **再次启动一整轮抓取** → CTU 已让小车移动 → **碰撞** |

### 2.2 完成信号与机械臂实际状态不同步

| 旧版行为 | 后果 |
|----------|------|
| 循环结束即发送 `GRASP_OVER`，未确认机械臂已回到安全位并静止 | CTU 认为可动车，机械臂可能仍在中间位或仍在运动 |
| 部分异常分支只 `return`，**未上报** `GRASP_OVER` / `GRASP_ERR` | CTU 等待超时后重发指令，叠加 2.1 问题 |

### 2.3 检测逻辑导致提前结束或漏抓

| 旧版行为 | 后果 |
|----------|------|
| 每轮循环用 `detect_obj()` 判断是否继续；视觉检测不稳定时可能 **误判为 0** | 提前发送 `GRASP_OVER`，与现场实际不一致 |
| `count == 0` 时未发送完成信号 | CTU 状态机异常 |

---

## 三、修改概述

新版 `ctu_conn.py` 在 **不改变 CTU 通信协议**（`ctu_protocol.py` 命令字与帧格式不变）的前提下，从 **线程模型、指令过滤、归位确认、异常上报** 四方面加固，避免「已完成仍再抓」和「未归位就动车」。

---

## 四、具体修改内容

### 4.1 抓取改为独立线程执行（修复 2.1）

**旧版**：`process_data()` → 直接调用 `go_grasp(cmd)`，阻塞监听线程。

**新版**：

- 收到 `CTU_GRASP_START` 后立即置 `grasp_running_flag = True`，并启动 **后台线程** `_go_grasp_in_thread()` 执行抓取。
- 监听线程持续 `recv()`，可对重复指令做过滤（见 4.2）。

### 4.2 分拣指令过滤与冷却窗（修复 2.1、2.2）

**新增逻辑**：

1. **抓取进行中**：若 `grasp_running_flag == True`，丢弃新的 `CTU_GRASP_START`，并写日志  
   `丢弃 CTU_GRASP_START：上一轮抓取仍在进行`

2. **完成后的冷却时间**（默认 **2 秒**）：发送 `GRASP_OVER` 后，在冷却期内拒绝新的 `CTU_GRASP_START`，避免 CTU 重发或粘包指令立刻触发第二轮  
   `丢弃 CTU_GRASP_START：处于 GRASP_OVER 冷却窗（剩余 x.xxs）`

3. **发送锁** `_send_lock`：多线程下 `safe_send` 互斥，避免心跳与业务帧交错异常。

### 4.3 发送 `GRASP_OVER` 前强制归位并确认静止（修复 2.2）

**新增方法** `_settle_arm_and_send_over()`，在 **正常结束** 与 **未检测到物品** 时均调用：

1. 机械臂运动到 `init_pose`（初始安全位）；
2. 轮询 `rm_get_current_arm_state()`，当关节角连续多次变化小于阈值时，判定为 **已静止**；
3. 再发送 `GRASP_OVER`，并启动冷却窗。

避免「指令已报完成、机械臂仍在动」导致与小车冲突。

### 4.4 抓取循环逻辑优化（修复 2.3）

| 项目 | 旧版 | 新版 |
|------|------|------|
| 循环退出条件 | 每次循环前 `detect_obj > 0` | 至少完成 **初始检测数量** `min_attempts` 次后，才允许因 `detect_obj==0` 退出 |
| 未检测到物品 | 不发 `GRASP_OVER` | 归位后仍发 `GRASP_OVER` |
| 变量引用 | 使用全局 `grasp`（易错） | 统一使用 `self.grasp` |

### 4.5 异常路径兜底（修复 2.2）

**旧版**：异常时仅清除 `grasp_running_flag`，CTU 可能收不到结束信号。

**新版**：

1. 尝试 `rm_set_arm_stop()` 停止运动；
2. 尝试归位并等待静止；
3. 优先上报 **`GRASP_ERR`**；失败则退化为 **`GRASP_OVER`**；
4. `finally` 中若仍未上报，至少进入冷却窗，降低立刻重入抓取的概率。

---

## 五、修复后的通信时序（示意）

```
CTU                          机械臂上位机 (ctu_conn.py)
 |                                    |
 |-- CTU_GRASP_START --------------->|  监听线程：置 flag，启动抓取线程
 |                                    |  抓取线程：detect → 循环 obj_grasp
 |<-- GRASP_COUNT / GRASP_START -----|  （监听线程仍可收包，重复 START 丢弃）
 |                                    |
 |                                    |  归位 init_pose → 确认静止
 |<-- GRASP_OVER --------------------|  进入 2s 冷却，拒收新 START
 |                                    |
 |  （小车可安全移动）                  |
 |-- CTU_GRASP_START (重发) --------->|  冷却期内：丢弃，不执行
```

---

## 六、部署与替换说明

### 6.1 需要更新的文件

| 文件 | 说明 |
|------|------|
| `ctu_conn.py` | **必须替换**为新版 |
| `grasp_zy_zhiyuanv1.py`（或现场使用的 Grasp 模块） | 需包含 `detect_obj`、`obj_grasp` 等接口，与 `ctu_conn` 配套 |
| `ctu_protocol.py` | 无需修改 |
| `RunGraspd.service` | 启动入口不变，仍执行 `ctu_conn.py`；路径按现场配置 |

### 6.2 部署步骤（参考）

```bash
# 1. 备份旧程序
cp ctu_conn.py ctu_conn.py.bak

# 2. 覆盖新版 ctu_conn.py 后重启服务
sudo systemctl daemon-reload
sudo systemctl restart RunGraspd.service
sudo systemctl status RunGraspd.service
```

### 6.3 日志查看

- 若 service 已配置持久日志：查看项目目录下 `logs/rungrasp.log`
- 或：`sudo journalctl -u RunGraspd.service -f`

---

## 七、现场可调参数

均在 `ctu_conn.py` 类 `CTUConn` 顶部，可按实际节拍微调：

| 参数 | 默认值 | 含义 |
|------|--------|------|
| `GRASP_COOLDOWN_S` | 2.0 | 发送 `GRASP_OVER` 后拒收新分拣指令的秒数 |
| `SETTLE_TIMEOUT_S` | 5.0 | 等待机械臂静止的最长时间（秒） |
| `SETTLE_STABLE_HITS` | 3 | 连续多少次关节读数稳定才算静止 |
| `SETTLE_JOINT_EPS` | 0.05 | 关节角稳定判定阈值（度） |

**建议**：若 CTU 在收到 `GRASP_OVER` 后很快发车，可将 `GRASP_COOLDOWN_S` 调至 **2.5～3.0**；若机械臂归位较慢，可将 `SETTLE_TIMEOUT_S` 调至 **6～8**。

---

## 八、验证建议

1. **正常分拣**：完成一轮后，日志应出现 `机械臂已静止` → `GRASP_OVER 已上报` → `进入 2.0s 冷却窗`；小车再动，机械臂不应再次伸出。
2. **CTU 重发指令**：冷却期内日志出现 `丢弃 CTU_GRASP_START：处于 GRASP_OVER 冷却窗`，且无新一轮抓取。
3. **空箱/无物**：`未检测到物品，归位并上报 GRASP_OVER`，CTU 不应一直等待。
4. **异常中断**：人为断网或触发异常后，应看到 `GRASP_ERR` 或兜底 `GRASP_OVER`，服务不崩溃。

---

## 九、日志关键字（便于现场排查）

| 日志内容 | 含义 |
|----------|------|
| `丢弃 CTU_GRASP_START：上一轮抓取仍在进行` | 防重复抓取生效 |
| `丢弃 CTU_GRASP_START：处于 GRASP_OVER 冷却窗` | 防完成后立刻再抓生效 |
| `机械臂已静止` | 归位确认通过，即将发 `GRASP_OVER` |
| `GRASP_OVER 已上报，进入 x.xs 冷却窗` | 正常完成 |
| `已上报 GRASP_ERR` | 异常结束，已通知 CTU |
| `等待机械臂静止超时` | 归位偏慢，需关注机械臂或调大 `SETTLE_TIMEOUT_S` |

---

## 十、说明与限制

1. 本次修改 **仅涉及上位机 `ctu_conn.py` 与 CTU 的交互时序**，未改 CTU 侧程序；若 CTU 在冷却期外仍高频重发指令，需结合 CTU 超时策略一并确认。
2. 协议层命令定义仍以 `ctu_protocol.py` 为准：`GRASP_OVER (0x82)` 表示「料箱清空并归位完成」；新版保证上报该指令时 **已执行归位与静止确认**。
3. 旧版代码保留为 `ctu_old.py` 仅供对比，**现场请勿再使用**。

---

**联系人**：开发方  
**备注**：本文档对应代码仓库内 `ctu_conn.py` 当前版本；部署前请确认 `RunGraspd.service` 中 `WorkingDirectory` 与 `ExecStart` 路径与现场一致。
