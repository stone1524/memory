<div align="center">

# ⚡ memory

**人类的笔记需要散文与文件夹，但 AI 的长期记忆不需要。**

[![Version](https://img.shields.io/badge/version-v0.4.0-blue.svg)](https://github.com/stone1524/memory)
[![Rust](https://img.shields.io/badge/rust-1.85%2B-orange.svg)](https://www.rust-lang.org/)
[![MCP](https://img.shields.io/badge/MCP-4_个深模块原语-00A86B.svg)](https://modelcontextprotocol.io/)
[![Platforms](https://img.shields.io/badge/platform-Windows_%7C_macOS_%7C_Linux-lightgrey.svg)](https://github.com/stone1524/memory/releases)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

[English](README.md) | **简体中文**

*Rust 单二进制纯 AI 极效记忆内核 · 单文件 SQLite 双时态图谱 · `<3ms` 热守护进程 · 本地 INT8 多语种混合检索 · 全生态 MCP / HTTP / OpenAPI / CLI · 端到端加密快照*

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
        HTTP["MCP Streamable HTTP (/mcp)<br/>Claude Web · Dify · LangGraph"]
        REST["REST + OpenAPI 3.1 (/v1/*)<br/>ChatGPT Actions · OpenWebUI · 自研 SDK"]
        CLI["结构化极速 CLI (memory)"]
    end

    subgraph Daemon["跨平台单实例热守护进程 (空闲 30 分钟自动休眠)"]
        IPC["本地 IPC 管道<br/>Windows Named Pipe / Unix Socket + Loopback HTTP"]
        ENG["4 深模块引擎<br/>boot · recall(预算装箱) · commit(实时去重) · ops"]
        VEC["混合检索引擎<br/>INT8 多语种 ONNX + f16 SIMD + FTS5 + ACT-R 衰减"]
        DB[("brain.db (SQLite WAL)<br/>L0 核心槽 · L1 双时态命题 · 关系边 · SHA-256 审计链")]
        COLD[("cold/archive-YYYY.db<br/>超 30 天失效历史自动冷沉")]
    end

    subgraph Southbound["后台异步运维层"]
        LLM["可插拔异步记忆蒸馏器<br/>OpenAI · DeepSeek · Ollama · Anthropic · Gemini"]
        BKP["端到端加密备份<br/>zstd + ChaCha20-Poly1305 + GFS 轮转"]
    end

    STDIO --> IPC
    CLI --> IPC
    HTTP --> IPC
    REST --> IPC
    IPC --> ENG
    ENG --> VEC
    VEC --> DB
    DB -.->|满 30 天自动冷沉| COLD
    LLM -.->|memory distill| ENG
    BKP -.->|memory backup| DB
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
# macOS (Apple Silicon / Intel) & Linux (x86_64)
curl -fsSL https://raw.githubusercontent.com/stone1524/memory/main/install.sh | sh
```

**方式 B：手动下载或源码编译（Rust 1.85+）**

可直接在 [GitHub Releases](https://github.com/stone1524/memory/releases/latest) 下载各平台单文件二进制（附 `SHA256SUMS.txt`），或本地编译：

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

### ✨ `v0.3.0` 智能跃迁亮点
- **零子进程 Git Auto-Scope 与双层融合检索**：`<0.1ms` 纯 Rust 解析 `.git`（兼容 Worktree）与 `.memory-scope`。未指定 `--scope` 召回时自动对当前项目域（`1.35x`）与 `global`（`1.10x`）做软亲和度置顶且不屏蔽跨项目记忆；显式 `--scope proj:<repo>` 自动融合 `proj:<repo>` + `global`（加 `--strict-scope` 或 `=proj:<repo>` 严格隔离）；支持 `path:<glob>` 标签按当前文件加权（`1.30x`）。
- **两阶段冲突感知闭环蒸馏 + 守护进程后台自调度**：Schema 升级至 `v2` 记录 `scope_hint` 与 `source_ref` 防重入；灰区候选（`0.80 <= cos < 0.985`）经批量裁决输出 `NOOP / SUPERSEDE / CONTRADICT / COEXIST`，内置**人工 `rule` 保护护栏**（永不静默覆盖人工规则）；守护进程空闲自动执行锁外蒸馏（`>=45s`）与 24h 夜间维护。
- **跨客户端原生 Fail-Open Hooks（`memory hook`）**：单二进制原生实现（`<=1.5s` 硬超时兜底、隐私红线拦截 + 凭据脱敏、32 KB 增量日志游标），支持 Antigravity、Claude Code 与 Cursor 开局自动注入（`<=280 tokens`）与会话结束静默沉淀。
- **引擎并发与自升级加固**：无锁 `boot_etag`（`<0.2ms`）、锁外批量 ONNX 编码、零堆分配 Top-K + 128 槽 Query LRU、`hit_count` 事务延迟批刷，以及 `memory upgrade` 免配额重定向降级与 Token 支持。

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
  - 用英文问也能精准命中中文规则（反之亦然），由本地 `multilingual-e5-small` ONNX + FTS5 RRF 混合驱动。

### 2. 一等公民 CLI 高频速查

所有命令默认输出单行紧凑 JSON；可传 `--format tsv` 供 Shell 管道极致省 Token，或 `--format pretty` 便于人工调试。所有写入命令支持 `--stdin`（自动兼容 UTF-8 与 Windows PowerShell GBK 管道）及 `--file <path>`：

```bash
# 会话启动快照与 L0 核心槽读写
memory boot --etag <etag>
memory l0 get
memory l0 set persona --stdin

# 按 Token 预算装箱的跨语言混合召回 & 按 ID 直查
memory recall "SQLite 冷热归档架构" --budget 600 --format tsv
memory recall "privacy protection" --scope proj:secondbrain --kind rule,decision --hist
memory get c_9x4k2m1a c_3b7d8e2f

# 原子写入（行内文本 / --stdin / --file / 批量 --json）
memory commit "实时记忆内核采用单文件 SQLite WAL + 按年冷分片归档。" \
  --kind decision --scope proj:memory --tags rust,sqlite --sup c_old12345
echo "多行或中文规则" | memory commit --stdin --kind rule --scope global

# 乐观锁修订、可逆软失效（零物理删除）与热/冷库一键恢复
memory set c_9x4k2m1a --ver a1b2c3d4 "修订后的规则正文"      # 或显式 --force（审计留痕）
memory inval c_9x4k2m1a:a1b2c3d4 --reason "已替代"           # 批量支持多组 id:ver 或 --force
memory restore c_9x4k2m1a                                    # 或 --batch <batch_id>
memory episode --file ./session-notes.txt                    # 投递原始片段进 L2 待蒸馏队列

# 一键体检、原地增量补齐 ONNX 向量与跨平台守护进程管理
memory doctor
memory ops status && memory ops verify-audit && memory ops reindex && memory ops nightly
memory daemon status | memory daemon start | memory daemon stop | memory daemon restart
```

### 3. 全生态 HTTP / MCP Streamable HTTP / OpenAPI 3.1 接入

本地热守护进程运行时会自动监听回环地址 `http://127.0.0.1:47321`（空闲 30 分钟自动休眠释放内存，下次调用毫秒级拉起）：

- **健康检查**：`GET http://127.0.0.1:47321/health`
- **OpenAPI 3.1 规范**：`GET http://127.0.0.1:47321/openapi.json`（可直接导入 OpenWebUI、Dify、ChatGPT Actions）
- **MCP Streamable HTTP**：`POST http://127.0.0.1:47321/mcp`
- **REST 端点**：`POST /v1/boot`、`/v1/recall`、`/v1/commit`、`/v1/ops`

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

### 5. 端到端加密备份、离线异步蒸馏与一键热升级

```bash
# 生成 zstd + Argon2id + ChaCha20-Poly1305 端到端加密快照（自动执行 7日/4周/12月 GFS 轮转）
memory backup --key "$MEMORY_BACKUP_KEY"
memory restore-snapshot /path/to/snapshot.sbk --key "$MEMORY_BACKUP_KEY"

# 后台异步蒸馏 L2 原始对话碎片（支持 OpenAI / DeepSeek / Ollama / Anthropic / Gemini）
MEMORY_LLM_PROVIDER=openai MEMORY_LLM_API_KEY="sk-..." MEMORY_LLM_MODEL="gpt-4o-mini" \
  memory distill --limit 20

# 检查或执行 SHA-256 / Ed25519 验签自更新（支持 Windows 运行中无中断二进制替换）
memory upgrade --check
memory upgrade
```

### 6. 环境变量与支持的本地 ONNX 模型

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `MEMORY_DATA_DIR` | 系统本地数据目录 | 存放 `brain.db`、`cold/`、`models/`、`snapshots/` |
| `MEMORY_MODEL` | `multilingual-e5-small` | 本地 ONNX 语义向量模型（首次调用自动缓存到本地） |
| `MEMORY_NO_SEMANTIC` | `false` | 设为 `true`（或传 `--no-semantic`）时切换为纯 FTS5 BM25 零模型模式 |
| `MEMORY_HTTP_PORT` | `47321` | 本机 HTTP / Streamable MCP 端口 |
| `MEMORY_AGENT` | `cli` | 写入 SHA-256 审计链的 Agent 来源标识 |
| `MEMORY_BACKUP_KEY` | — | `backup` / `restore-snapshot` 加解密口令 |
| `MEMORY_LLM_PROVIDER` / `MEMORY_LLM_BASE_URL` / `MEMORY_LLM_API_KEY` / `MEMORY_LLM_MODEL` | `openai` | 可选的后台异步蒸馏（`memory distill`）LLM 接口配置 |

**内置支持的本地 ONNX 模型（`--model` / `MEMORY_MODEL`）**：
`multilingual-e5-small` *（默认，384 维）* · `multilingual-e5-base` *（768 维）* · `multilingual-e5-large` *（1024 维）* · `bge-small-zh-v1.5` *（512 维）* · `bge-large-zh-v1.5` *（1024 维）* · `all-minilm-l6-v2` / `all-minilm-l6-v2-q` *（384 维）* · `jina-embeddings-v2-base-code` *（768 维）*。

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
