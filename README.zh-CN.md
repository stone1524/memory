<div align="center">

# ⚡ memory

**人类的笔记需要散文与文件夹，但 AI 的长期记忆不需要。**

[![Version](https://img.shields.io/badge/version-v0.5.1-blue.svg)](https://github.com/stone1524/memory)
[![Rust](https://img.shields.io/badge/rust-1.85%2B-orange.svg)](https://www.rust-lang.org/)
[![MCP](https://img.shields.io/badge/MCP-4_个深模块原语-00A86B.svg)](https://modelcontextprotocol.io/)
[![Platforms](https://img.shields.io/badge/platform-Windows_%7C_macOS_%7C_Linux-lightgrey.svg)](https://github.com/stone1524/memory/releases)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

[English](README.md) | **简体中文**

*Rust 单二进制纯 AI 极效记忆内核 · 单文件 SQLite 双时态图谱 · `<0.4ms` AVX2+F16C SIMD 混合检索 · 热守护进程 · 4 原语 MCP/HTTP/OpenAPI/CLI · 零依赖内嵌 `/ui` · 无服务端多端 E2EE 同步*

</div>

---

> 市面上绝大多数 AI 记忆 MCP 都在迁就人类可读的 Markdown 文件夹：单次挂载浪费近 8,000 Token 的 15+ 浅层 CRUD Schema、承受秒级 Python/Node 冷启动、长期运行后被重复碎片与过时散文淹没。
>
> **`memory`** 是彻底剥离人类可读性包袱、专为 **机器极速与极致 Token 效率** 打造的跨平台 **Rust 单二进制记忆内核**——零 Markdown 同步税、零外部向量库服务、零云端绑定。

## ✨ 核心突破对比

| 维度 | 传统 Markdown / Python MCP | `memory`（Rust 纯 AI 内核） |
|---|---|---|
| **真相源存储** | 散碎 `.md` 文件 + YAML 文本解析 + 文件锁与脏标记竞争 | **单文件 SQLite WAL (`brain.db`)** + 按年自动冷分片 (`cold/archive-YYYY.db`) |
| **冷启动与内存** | ~1,900ms 冷启动 · 多开客户端占用 180MB × N | **`<3ms` 透明 `stdio` 薄壳** → 自动唤醒单实例本地热守护进程（空闲 30 分钟自动休眠） |
| **工具定义税** | 15 个细粒度工具占用 ~7,745 Tokens | **直省 86% Token** —— **4 个深原语**（`mem_boot` / `mem_recall` / `mem_commit` / `mem_ops`）+ 单行短键紧凑 JSON |
| **混合检索引擎** | 评分前全量拉正文 + Python 倒排 + 全排序 | **两级加权 FTS5 (`jieba-rs` + NFKC) + 硬件 `AVX2+F16C+FMA` SIMD `f16` 向量池 + 余弦校准 RRF + `--hist` 冷库穿透 + `--explain` 拆解** |
| **防膨胀自愈** | 重复记录与旧决策永久堆积 | **写入 0ms 余弦去重与冲突护栏**、`memory compact` / `memory adjudicate`（人类规则保护）、`memory sync-rules` 规则投射、TTL 过期与 90 天衰减 |
| **全生态 AI 兼容** | 仅支持单一 MCP stdio | **MCP `stdio` + Streamable HTTP (`/mcp`) + REST/OpenAPI 3.1 (`/v1/*`) + 零依赖内嵌 `/ui` 控制台 + CLI + 原生生命周期 Hook** |
| **安全与多端同步** | 明文数据库推送 / 手动拷贝冲突 | **物理零删除**、SHA-256 审计链、**`.sbk` 密文快照**、**无服务端 `.sbo` 端到端加密增量多端同步 (`memory sync`)**、Ed25519 发布签名 |

---

## 🏗️ 架构总览

```mermaid
flowchart LR
    subgraph Northbound["北向全 AI 接入层"]
        STDIO["MCP stdio 薄壳 (<3ms)<br/>Claude Code · Codex · Cursor · Antigravity · ZCode"]
        HTTP["MCP Streamable HTTP (/mcp) & 内嵌 /ui<br/>Claude Web · Dify · LangGraph · 本机浏览器"]
        REST["REST + OpenAPI 3.1 (/v1/*)<br/>ChatGPT Actions · OpenWebUI · 自研 SDK"]
        CLI["结构化极速 CLI + 原生 Fail-Open Hooks (memory)"]
    end

    subgraph Daemon["跨平台单实例热守护进程 (config.toml + 空闲休眠)"]
        IPC["本地 IPC 管道<br/>Windows Named Pipe / Unix Socket + Loopback HTTP"]
        ENG["4 深模块引擎<br/>boot · recall(预算/explain) · commit(实时去重) · ops"]
        VEC["混合检索引擎<br/>INT8 ONNX + AVX2/F16C SIMD f16 + 加权 FTS5 + ACT-R"]
        DB[("brain.db (SQLite WAL)<br/>L0 核心槽 · L1 双时态命题 · 关系边 · SHA-256 审计链")]
        COLD[("cold/archive-YYYY.db<br/>超 30 天自动冷沉 · --hist 透明穿透")]
    end

    subgraph Southbound["后台智能运维与同步层"]
        LLM["异步蒸馏 / 瘦身 / 冲突裁决<br/>OpenAI · DeepSeek · Ollama · Anthropic · Gemini"]
        SYNC["加密快照 (.sbk) & 多端增量同步 (.sbo)<br/>zstd + Argon2id + ChaCha20-Poly1305"]
        RULES["受控规则单向投射 (sync-rules)<br/>AGENTS.md · CLAUDE.md · .cursor/rules/"]
    end

    STDIO --> IPC
    CLI --> IPC
    HTTP --> IPC
    REST --> IPC
    IPC --> ENG
    ENG --> VEC
    VEC --> DB
    DB <-.->|满 30 天冷沉 / --hist| COLD
    LLM -.->|auto-distill / compact| ENG
    SYNC -.->|backup / sync 推拉| DB
    ENG -.->|sync-rules| RULES
```

---

## 🚀 快速开始

### 1. 安装

**方式 A：一行脚本安装（推荐，内置 Fail-Closed SHA-256 校验 + 自动写入 PATH + 本地 ONNX 语义检索）**

```powershell
# Windows (PowerShell)
irm https://raw.githubusercontent.com/stone1524/memory/main/install.ps1 | iex
```

```bash
# macOS (Apple Silicon / Intel) & Linux (x86_64 / ARM64)
curl -fsSL https://raw.githubusercontent.com/stone1524/memory/main/install.sh | sh
```

**方式 B：预编译二进制、Homebrew Formula 或源码编译（Rust 1.85+）**

可直接在 [GitHub Releases](https://github.com/stone1524/memory/releases/latest) 下载 **5 平台** 单文件二进制（Windows x64、Linux x64/ARM64、macOS ARM64/x64，附 `SHA256SUMS.txt` 与 Homebrew `memory.rb`），或本地编译：

```bash
git clone https://github.com/stone1524/memory.git
cd memory
cargo build --release
```

### 2. 一键接入所有 AI 客户端（智能分流 MCP + CLI + 原生生命周期 Hooks）

```bash
# 自动模式（推荐）：按客户端特性自动分配最优模式，并无损挂载原生 Fail-Open 生命周期 Hooks
#   Antigravity / Cursor -> hybrid（MCP 热路径 + CLI 批量/降级）+ SessionStart/Stop 自动注入与捕获
#   Claude Code -> cli（0 MCP Schema Token）+ SessionStart/PreCompact/Stop Hooks
#   Codex / ZCode -> cli（0 MCP Schema Token，支持 Git Auto-Scope）
#   Windsurf / 未入 PATH -> mcp
memory connect --target all --mode auto --hooks auto

# 随时安全关闭 Hooks（绝不破坏原有第三方 hooks.json / settings.json 配置）
memory connect --target all --mode auto --hooks off

# 一键体检（含 Git Auto-Scope、Hooks 状态、向量覆盖率与活跃冲突数）
memory doctor --format pretty
memory ops conflicts
```

### ✨ `v0.5.0` 统一长文与分布校准版核心亮点
- **原生多节长文图谱（`ClaimKind::Doc` + `EdgeRel::HasSection`）**：通过 `mem_commit`（`op: "doc"`）直接写入结构化长文，自动按 H2 / `>400` Token 分节向量化并带文档级哈希锁（`expected_v`）；`mem_recall` 命中任一节时一跳附带同文档 `toc` 目录，完整保持 **4 个 MCP 原语（`< 8,000B`）** 不膨胀。
- **默认切换 `bge-small-zh-v1.5`（512 维）+ 语料余弦 z-score 自动校准（`PoolCalibration`）**：自动采样库内两两余弦分布动态校准 `sem_floor` / `sem_floor_cross` / `warn_floor`；新增绝对相关性截断使无答案查询主动返回空集，并将 `hit_boost` 封顶至 `<= 1.05`。
- **封存隐私作用域 `private:*` 与 `memory import-private`**：在 8 条自动通道（默认 `recall`、`boot`、`SessionStart`、`sync-rules`、LLM 蒸馏/瘦身/裁决、冲突扫描、Markdown 导出、E2EE 同步）硬编码排除 `private:*`，仅显式 `strict_scope=true` 指定 `private:*` 时可读；用户可在本机终端直接运行 `memory import-private` 导入私密笔记。
- **阶段生命周期 TTL 与单向只读 Markdown 镜像**：支持阶段性 `fact`/`decision` 携带 `valid_days` 自动过期（`rule`/`pitfall` 永久免疫），90 天零命中非规则条目自动软归档进可回滚批次，并增量导出只读 Markdown 镜像（`export_dir` + `weekly-digest.md` + 每日 Git 快照）。
- **10 客户端统一接入与漂移巡检（`memory connect`）**：覆盖一等公民 4 端（`antigravity`、`claude`、`codex`、`cursor`）与通用模板 6 端（`zcode`、`gemini-cli`、`vscode`、`windsurf`、`cline`、`opencode`），内置 `--retire-secondbrain` 一键注销旧 `obsidian-second-brain` 并在 `memory doctor` 输出 `client_drift`。
- **工作区路径映射与 120 / 160 `SessionStart` 预算拆分**：280 Token 启动预算拆分为 `L0 <= 120`（仅 `focus` + `rules`，`persona` 按需召回）+ 当前项目 Top-3 条目 `<= 160`，非 Git 工作区自动命中 `[scopes]` 路径映射。

### 📊 真实生产语料收敛实测（`v0.4.0 → v0.5.0`，P0 → P5 验收门禁）

基于 30 条中文黄金评测集（24 条正例 + 6 条无答案负例，115 条活跃向量，本地 `bge-small-zh-v1.5` 512 维 + `AVX2+F16C+FMA`）：

| 验收指标 | `v0.4.0` 基线 (P0) | `v0.5.0` 收敛后 (P5) | 门禁要求 |
|---|---|---|---|
| **Recall@1 / Recall@3 / Recall@5** | — | **`100%` (`1.00`) · MRR `1.00`** | `>= 90%` |
| **Top-3 无关结果率** | — | **`6.25%`** | `<= 15%` |
| **无答案查询正确返回空集率** | `0%`（平均浪费 ~1,092 tok） | **`83.3%`** | `>= 80%` |
| **活跃冲突误报数** | `40`（硬编码 `0.90` 阈值） | **`2`**（z-score + 同 scope + 词法门禁） | `<= 2` |
| **热混合检索延迟** | — | **`p50 = 2.80 ms` · `p95 = 5.58 ms`** | `<= 10 ms` |
| **SessionStart 上下文注入** | 仅 L0（吃满 280 tok） | **`<= 280` tok**（`L0 <= 120` + 项目 Top-3 `<= 160`） | `<= 280` tok 且含项目条目 |

### ✨ `v0.4.0` 既有核心能力
- **硬件 `AVX2 + F16C + FMA` SIMD 向量池 + 加权混合检索与评测门禁**：运行时自动启用硬件 SIMD 内积加速；FTS5 拆分为精确词/代码标识符主通道 + 降权中文 Bigram 兜底；支持 `memory recall --explain` 输出各维度打分拆解，以及 `memory eval` 黄金回归门禁（实测 `Recall@5 = 1.0`，`p50 = 0.26ms`，`p95 = 0.36ms`）。
- **冷库透明联邦穿透 (`--hist`)**：传入 `hist = true` 时按需只读穿透 `cold/archive-*.db`（同时支持全文搜索与精确 ID 查回并标注 `cold: true`），日常热路径 **0 开销**。
- **零依赖内嵌本地 Web 控制台 (`memory ui` / `GET /ui`)**：单文件内嵌暗色面板（约 15 KB、0 CDN、本机回环 Bearer 鉴权），支持 `--explain` 实时检索、冲突一键裁决（受人工规则护栏保护）、SVG 知识演化图谱、L0 槽位编辑与 L2 队列审计。
- **存量瘦身、冲突批处理与规则投射**：`memory compact` 将冗长旧笔记批量压缩为 `<40` token 零散文原子 Claim（自动 `supersede` 旧条目，零物理删除）；`memory adjudicate` 批量裁决冲突对并豁免同源报告兄弟章节 `[doc :: sec]`；`memory sync-rules` 将高优规则幂等投射到 `AGENTS.md` / `CLAUDE.md` / `.cursor/rules/memory-rules.mdc`。
- **无服务端多设备端到端加密增量同步 (`memory sync`)**：按设备追加写入 `ChaCha20-Poly1305 + zstd` 加密 `.sbo` 增量帧，安全直通 OneDrive / iCloud / Syncthing / 私有 Git，彻底避免多机 SQLite WAL 锁损坏。
- **Hooks v2 降噪 + 持久化 `config.toml`**：Antigravity 日志解析精准剥离 `GENERIC` 工具回显与 XML 元数据包装；单次融合 IPC `__boot_context` 将热启动钩子延迟压至 **`~36ms`**；`<data_dir>/config.toml`（`0600` 权限）彻底解决 GUI 宿主冷启 Daemon 丢失环境变量的问题。
- **5 平台构建 + Ed25519 签名闭环**：发布矩阵覆盖 Windows x64、Linux x64/ARM64、macOS ARM64/x64，自动产出 `SHA256SUMS.txt`、可选 Ed25519 `.sig` 签名与 Homebrew `memory.rb`。

接入完成后**重启对应 AI 客户端**即可生效；所选模式与 Hooks 状态会持久化在 `connect-state.json`，后续执行 `memory upgrade` 不会覆盖你的配置。

---

## 📖 使用指南

### 1. 在 AI 对话中直接使用（最常用，零手动操作）

完成 `memory connect` 后，日常无需敲命令，直接用自然语言跟 AI 对话即可：

- **开场自动加载上下文**：新会话会自动调用 `mem_boot`（后续携带 `etag` 仅回 32 字节、0 次 SQL 扫描）和 `mem_recall`。
- **随手沉淀规则 / 决策 / 踩坑**：
  - *“记住：我所有 Python 项目统一使用 `uv`，不要用 `pip`。”*
  - *“把刚才排查出的 Windows 管道继承问题记为 `proj:memory` 的 pitfall。”*
- **更新或推翻旧记忆**（自动建立双时态 `supersedes` 链路，物理零删除）：
  - *“更新一下记忆：本地服务端口改成 8080 了，替代掉旧规则。”*
- **中英文跨语言混合检索**：
  - 用英文问也能精准命中中文规则（反之亦然），由本地 `bge-small-zh-v1.5` ONNX + FTS5 RRF 混合驱动。

### 2. 一等公民 CLI 高频速查

所有命令默认输出单行紧凑 JSON；可传 `--format tsv` 供 Shell 管道极致省 Token，或 `--format pretty` 便于人工调试。所有写入命令支持 `--stdin`（自动兼容 UTF-8 与 Windows PowerShell GBK 管道）及 `--file <path>`：

```bash
# 会话启动快照与 L0 核心槽读写
memory boot --etag <etag>
memory l0 get
memory l0 set persona --stdin

# 按 Token 预算装箱的跨语言混合召回、打分拆解与冷库穿透
memory recall "SQLite 冷热归档架构" --budget 600 --format tsv
memory recall "privacy protection" --scope proj:secondbrain --kind rule,decision --explain
memory recall "历史迁移决策" --hist                          # 自动只读穿透 cold/archive-*.db
memory get c_9x4k2m1a c_3b7d8e2f --hist

# 原子写入（行内文本 / --stdin / --file / 批量 --json）
memory commit "实时记忆内核采用单文件 SQLite WAL + 按年冷分片归档。" \
  --kind decision --scope proj:memory --tags rust,sqlite --sup c_old12345
echo "多行或中文规则" | memory commit --stdin --kind rule --scope global

# 乐观锁修订、可逆软失效（零物理删除）与热/冷库一键恢复
memory set c_9x4k2m1a --ver a1b2c3d4 "修订后的规则正文"      # 或显式 --force（审计留痕）
memory inval c_9x4k2m1a:a1b2c3d4 --reason "已替代"           # 批量支持多组 id:ver 或 --force
memory restore c_9x4k2m1a                                    # 支持热库与冷库一键恢复
memory episode --file ./session-notes.txt                    # 投递原始片段进 L2 待蒸馏队列

# 持久化配置（打通 GUI 宿主冷启 Daemon 环境变量隔离）
memory config init --from-env
memory config set llm.model deepseek-v4.1-flash
memory config show                                           # 自动脱敏 api_key

# 存量长文瘦身、冲突批处理、规则投射与本地可视化控制台
memory compact --min-tokens 150 --dry-run                    # 预览可压缩的旧版长文条目
memory compact --min-tokens 150                              # 压缩为 <40 token 原子命题（零物理删除）
memory adjudicate --dry-run && memory adjudicate             # 批量裁决冲突（自动保护人工 Rule）
memory sync-rules --target all                               # 单向投射核心规则 -> AGENTS.md / CLAUDE.md / Cursor
memory ui                                                    # 打开本地控制台（http://127.0.0.1:47321/ui）

# 黄金评测门禁、一键体检与守护进程管理
memory eval --builtin --min-recall5 0.95
memory doctor --format pretty
memory ops status && memory ops conflicts && memory ops verify-audit && memory ops reindex && memory ops nightly
memory daemon status | memory daemon start | memory daemon stop | memory daemon restart
```

### 3. 全生态 HTTP / 内嵌控制台 (`/ui`) / MCP Streamable HTTP / OpenAPI 3.1

本地热守护进程运行时会自动监听回环地址 `http://127.0.0.1:47321`（空闲自动休眠释放内存，下次调用毫秒级拉起）：

- **内嵌本地可视化控制台**：`GET http://127.0.0.1:47321/ui`（直接运行 `memory ui` 自动带 `#token=...` 鉴权打开，支持 `--explain` 检索、一键裁决冲突、浏览 SVG 演化图谱、编辑 L0 槽位与查看 L2 队列）
- **健康检查**：`GET http://127.0.0.1:47321/health`
- **OpenAPI 3.1 规范**：`GET http://127.0.0.1:47321/openapi.json`（可直接导入 OpenWebUI、Dify、ChatGPT Actions）
- **MCP Streamable HTTP**：`POST http://127.0.0.1:47321/mcp`
- **REST 端点**：`POST /v1/boot`、`/v1/recall`、`/v1/commit`、`/v1/ops`、`/v1/resolve` · `GET /v1/graph`

自动生成的鉴权 Bearer Token 与接入配置保存在 `<data-dir>/http-client-info.json`：

```bash
curl -s http://127.0.0.1:47321/v1/recall \
  -H "Authorization: Bearer $(cat <data-dir>/http.token)" \
  -H "Content-Type: application/json" \
  -d '{"q":"安全红线与部署规则","budget":500}'
```

### 4. 从旧 Obsidian 知识库迁移 & 按需导出给人类看

```bash
# 洁净迁移活跃笔记入库（硬编码跳过 95_Private、98_Archive、.obsidian，自动将 40_Persona 蒸馏为 L0）
memory import-vault /path/to/your/ObsidianVault

# 需要人类阅读或备份文本时，随时一键导出为 Markdown 或 JSONL
memory export --format md --out ./memory-export
memory export --format jsonl --out ./memory-export.jsonl
```

### 5. 端到端加密备份、无服务端多端同步、异步蒸馏与一键热升级

```bash
# 生成 zstd + Argon2id + ChaCha20-Poly1305 端到端加密快照（自动执行 7日/4周/12月 GFS 轮转）
memory backup --key "$MEMORY_BACKUP_KEY"
memory restore-snapshot /path/to/snapshot.sbk --key "$MEMORY_BACKUP_KEY"

# 无服务端多设备 E2EE 增量同步（安全直通 OneDrive / iCloud / Syncthing / 私有 Git）
memory config set sync.dir "E:\\OneDrive\\AI-Memory-Sync"
memory sync push --key "$MEMORY_SYNC_KEY"
memory sync pull --key "$MEMORY_SYNC_KEY"
memory sync status

# 后台异步蒸馏、旧文瘦身与冲突批处理（自动读取环境变量或 <data_dir>/config.toml）
memory distill --limit 20
memory compact --min-tokens 150
memory adjudicate --limit 20

# 检查或执行 SHA-256 / Ed25519 验签自更新（支持 Windows 运行中无中断二进制替换）
memory upgrade --check
memory upgrade
```

### 6. 持久化配置 (`config.toml`)、环境变量与本地 ONNX 模型

可通过 `memory config init --from-env` 或 `memory config set <key> <val>` 将配置持久化至 `<data_dir>/config.toml`（环境变量优先级始终高于配置文件）：

| 环境变量 | 配置项 (`config.toml`) | 默认值 | 说明 |
|---|---|---|---|
| `MEMORY_DATA_DIR` | — | 系统本地数据目录 | 存放 `brain.db`、`cold/`、`models/`、`snapshots/`、`config.toml` |
| `MEMORY_MODEL` | `daemon.model` | `bge-small-zh-v1.5` | 本地 ONNX 语义向量模型（首次调用自动缓存到本地） |
| `MEMORY_NO_SEMANTIC` | — | `false` | 设为 `true`（或 `--no-semantic`）时切换为纯 FTS5 BM25 零模型模式 |
| `MEMORY_HTTP_PORT` | — | `47321` | 本机 HTTP / `/ui` / Streamable MCP 端口 |
| `MEMORY_AUTO_DISTILL` | `daemon.auto_distill` | `true` | 开启后台守护进程空闲（`>=45s`）锁外自动蒸馏 |
| `MEMORY_BACKUP_KEY` | — | — | `backup` / `restore-snapshot` 加解密口令 |
| `MEMORY_SYNC_KEY` | `sync.dir` | — | 无服务端 `.sbo` 多端 E2EE 同步口令与共享目录 |
| `MEMORY_LLM_PROVIDER` / `BASE_URL` / `API_KEY` / `MODEL` | `llm.*` | `openai` | `distill`、`compact`、`adjudicate` 与后台自动蒸馏 LLM 接口 |

**内置支持的本地 ONNX 模型（`--model` / `MEMORY_MODEL`）**：
`bge-small-zh-v1.5` *（v0.5+ 默认，512 维）* · `bge-large-zh-v1.5` *（1024 维）* · `multilingual-e5-small` *（384 维）* · `multilingual-e5-base` *（768 维）* · `multilingual-e5-large` *（1024 维）* · `all-minilm-l6-v2` / `all-minilm-l6-v2-q` *（384 维）* · `jina-embeddings-v2-base-code` *（768 维）*。

---

## 🧰 4 个深模块原语（短键紧凑 JSON）

| 工具 | 用途 | 响应亮点 |
|---|---|---|
| `mem_boot` | 会话启动（`etag?`, `scope?`） | `{"u":1,"e":"8f2a9c11","l0":{...},"scopes":{...},"q":0}`（无变更仅回 32 字节 `{"u":1,"e":"...","uc":true}`） |
| `mem_recall` | 混合 RRF + 一跳图谱 + 预算装箱 | `{"u":1,"tk":420,"h":[{"i":"c_9x4k2m","v":"a1b2c3d4","k":"decision","s":"proj:memory","t":...,"c":"..."}]}` |
| `mem_commit` | 原子批量增/改/失效/恢复/L0/碎片 | `{"ok":true,"e":"...","res":[...],"warn":[{"new_id":"...","near_id":"...","cos":0.89,"near_c":"..."}]}` |
| `mem_ops` | `status` · `queue` · `batches` · `verify_audit` · `nightly` | 状态诊断、SHA-256 审计链校验与冷热分层维护 |

---

## ♻️ 全自动生命周期治理（排列 · 清理 · 归档）

1. **磁盘零散碎文件**：无论沉淀 1 千条还是 50 万条记忆，硬盘永远只有固定 4 类对象（`brain.db` 热主库、`cold/archive-YYYY.db` 按年冷分片、`models/`、`snapshots/*.sbk`）。
2. **库内三维正交排列**：按 `scope`（`global` / `proj:<slug>` / `domain:<topic>` / `ephemeral`）× `kind`（`rule`/`decision` 永久免疫衰减）× `tier` 自动路由，彻底淘汰低效的文件夹树。
3. **三道自动清理与热冷分离**：入口 `cos >= 0.985` 幂等吞并 → 夜间异步蒸馏压缩与 90 天零命中普通事实软归档 → 失效满 30 天自动下沉冷分片并从热库卸载向量与倒排索引，**用上 5 年热检索依然恒定 `<3ms`，且支持随时 `hist=true` 或 `restore` 零丢失秒级回溯**。

---

## 📄 开源协议

[MIT](LICENSE)
