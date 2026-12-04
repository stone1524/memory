<div align="center">

# ⚡ memory

**人类的笔记需要散文与文件夹，但 AI 的长期记忆不需要。**

[![Version](https://img.shields.io/badge/version-v0.1.0-blue.svg)](https://github.com/stone1524/memory)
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
| **混合检索引擎** | 评分前全量拉正文 + Python 倒排 + 全排序 | **两阶段 C 级 FTS5 (`jieba-rs` + NFKC) + SIMD `f16` 向量池 + RRF + 一跳图谱 + `token_budget` 贪心装箱** |
| **防膨胀自愈** | 重复记录与旧决策永久堆积 | **写入 0ms 本地余弦去重（`>=0.985`）与冲突预警（`0.86..0.985`）**、双时态 `supersedes`、TTL 过期、90 天零命中事实自动归档 |
| **全生态 AI 兼容** | 仅支持单一 MCP stdio | **MCP `stdio` + MCP Streamable HTTP (`/mcp`) + REST/OpenAPI 3.1 (`/v1/*`) + 极速 CLI + 一键多端接入 (`memory connect`)** |
| **安全与防泄露** | 明文数据库推送 / 简陋正则扫描 | **物理零删除**、8 位短版本乐观锁、库内 SHA-256 哈希链审计、**`zstd + ChaCha20-Poly1305` 端到端密文快照（`.sbk`）** |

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

```bash
# 方式 1：npx 零配置启动（自动下载并校验 SHA-256 原生二进制）
npx -y @stone1524/memory@latest ops status

# 方式 2：从源码编译（Rust 1.85+）
git clone https://github.com/stone1524/memory.git
cd memory
cargo build --release

# 一键接入本机所有 AI 客户端（自动写入 MCP 配置、紧凑 SKILL.md 与 HTTP/OpenAPI 凭证）
memory connect --target all
```

### 常用极速命令

```bash
# 会话启动快照（后续携带 --etag 触发 19 字节 0-SQL 秒跳过）
memory boot

# 写入高密度原子命题（支持 rule | decision | pitfall | workflow | fact）
memory commit "实时记忆内核采用单文件 SQLite WAL + 按年冷分片归档。" \
  --kind decision --scope proj:memory --tags rust,sqlite

# 按 600 Token 预算自动贪心装箱的混合召回
memory recall "SQLite 冷热归档架构" --budget 600

# 生成 zstd + ChaCha20-Poly1305 端到端加密快照并执行 7日/4周/12月 轮转
memory backup --key "$MEMORY_BACKUP_KEY"

# 一键公钥/SHA-256 验签热升级（支持 Windows 运行中无中断交接并刷新客户端配置）
memory upgrade
```

---

## ♻️ 全自动生命周期治理（排列 · 清理 · 归档）

1. **磁盘零散碎文件**：无论沉淀 1 千条还是 50 万条记忆，硬盘永远只有固定 4 类对象（`brain.db` 热主库、`cold/archive-YYYY.db` 按年冷分片、`models/`、`snapshots/*.sbk`）。
2. **库内三维正交排列**：按 `scope`（`global` / `proj:<slug>` / `domain:<topic>` / `ephemeral`）× `kind`（`rule`/`decision` 永久免疫衰减）× `tier` 自动路由，彻底淘汰低效的文件夹树。
3. **三道自动清理与热冷分离**：入口 `cos >= 0.985` 幂等吞并 → 夜间异步蒸馏压缩与 90 天零命中普通事实软归档 → 失效满 30 天自动下沉冷分片并从热库卸载向量与倒排索引，**用上 5 年热检索依然恒定 `<3ms`，且支持随时 `hist=true` 或 `restore` 零丢失秒级回溯**。

---

## 📄 开源协议

[MIT](LICENSE)
