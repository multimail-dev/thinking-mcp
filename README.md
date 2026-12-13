# thinking-mcp

thinking-mcp is a local Model Context Protocol (MCP) server that models how you make decisions and reason through tradeoffs, storing your heuristics, mental models, values, tensions, assumptions, preferences, questions, projects, and ideas in a typed SQLite graph. Rather than acting as a flat transcript archive, it captures the underlying patterns behind your choices and connects them through typed edges such as `supports`, `contradicts`, `depends_on`, `derived_from`, and `evolved_into`.

When an agent queries the graph, thinking-mcp combines five ranking signals using Reciprocal Rank Fusion: vector similarity, keyword overlap, type-aware activation decay, recorded decision outcomes, and graph PageRank. Structurally central patterns and battle-tested heuristics rise to the top while unreferenced ideas gradually decay, giving your agent ranked evidence about your reasoning before it proposes a course of action.

Everything stays local in a single SQLite database file (`~/.thinking-mcp/mind.db` by default, created with `0600` permissions inside a `0700` directory), with no background database daemon or telemetry. Outbound calls to embedding and extraction providers require Node.js 24.7.0 or newer and enforce TLS 1.3 with hybrid post-quantum key exchange (`X25519MLKEM768`) and 256-bit symmetric ciphers, with no classical fallback and no redirect following.

## Quickstart

Post-quantum TLS 1.3 transport (`X25519MLKEM768`), SQL parameterization fixes, and framing seed fixes live on `main` ahead of the next npm release. Do not install the older `@multimail/thinking-mcp@0.2.0` npm package, which is deprecated and predates these changes. Build and run directly from `multimail-dev/thinking-mcp` with Node.js `>=24.7.0`:

```bash
git clone https://github.com/multimail-dev/thinking-mcp.git
cd thinking-mcp
npm install
npm run build
```

Then point your MCP client (Claude Code, Claude Desktop, Cursor, Windsurf, or any stdio MCP host) at the built entrypoint:

```json
{
  "mcpServers": {
    "thinking": {
      "command": "node",
      "args": ["/absolute/path/to/thinking-mcp/dist/index.js"],
      "env": {
        "VOYAGE_API_KEY": "pa-...",
        "ANTHROPIC_API_KEY": "sk-ant-..."
      }
    }
  }
}
```

For fully local embeddings with Ollama instead of Voyage AI, set `THINKING_MCP_EMBEDDING_PROVIDER=ollama` (and optionally `OLLAMA_URL`, which defaults to `http://localhost:11434`). `ANTHROPIC_API_KEY` is optional if you pass `nodeType` explicitly to `capture`.

## First run and `framing.yaml`

On first startup against a fresh database, thinking-mcp seeds starter framing directives from `framing.yaml` into the `framing` table. Framing directives are lens-shaping questions returned verbatim by `get_framing` before substantive responses, separate from similarity or activation ranking, and hard-capped at 5 directives. You can edit `framing.yaml` before initializing a new database or replace active directives at any time with `seed_framing`.

To populate your initial cognitive graph, invoke the `bootstrap` tool. It guides an agent through a 5-phase Q&A starting from a recent decision and working backward into your heuristics, mental models, tensions, and assumptions, feeding each answer into `capture`.

## How it works

When `capture` is called without an explicit `nodeType` and `ANTHROPIC_API_KEY` is set, Claude Haiku classifies the input against an ordered checklist across nine node types (`heuristic`, `mental_model`, `tension`, `preference`, `value`, `assumption`, `question`, `project`, `idea`) and proposes typed relationships. If `nodeType` is supplied, extraction is skipped and the node is stored directly.

Edges are added in two stages:

1. **Extraction-suggested relationships.** Relationships identified during classification become typed edges between matching nodes in the graph.
2. **Vector similarity.** New nodes link to semantically close active nodes using inferred edge types (for example, a heuristic near a value becomes `derived_from`, and a tension near a value becomes `contradicts`).

Graph PageRank propagates structural importance across active nodes and edges. Retrieval in `what_do_i_think` fuses five signals via Reciprocal Rank Fusion:

- **Vector similarity**: semantic closeness to the query
- **Keyword overlap**: exact term matches in node summaries
- **Activation**: recency and reinforcement, with type-specific decay rates
- **Outcome history**: exponential moving average track record from `record_outcome`
- **PageRank**: structural importance in the active graph

## Tools

| Tool | What it does | Side effects |
|------|-------------|-------------|
| `ping` | Health check with active node, chunk, and edge counts plus DB path | READ-ONLY |
| `what_do_i_think` | Query active thinking on a topic with 5-signal ranking: vector, keyword, activation, outcome, and PageRank | WRITES (bumps activation) |
| `what_connects` | Find bridges between two domains across active process nodes | READ-ONLY |
| `what_tensions_exist` | Surface active tension nodes, contradicts edges, and low-confidence assumptions | READ-ONLY |
| `where_am_i_uncertain` | Find active low-confidence or untested patterns | READ-ONLY |
| `suggest_exploration` | Surface forgotten (low-activation) active nodes using similarity plus PageRank | READ-ONLY |
| `how_would_user_decide` | Reconstruct likely reasoning inputs for a new decision, ranked with structural importance | READ-ONLY |
| `what_has_changed` | Timeline of active nodes, evolution chains, and outcome history for a domain | READ-ONLY |
| `capture` | Add a thought with optional typed extraction and automatic edge creation | WRITES |
| `correct` | Update a node summary, supersede old chunks, and boost activation (+2.0) | WRITES |
| `record_outcome` | Track decision results (-1.0 to 1.0), blend into node track record, and propagate to active neighbors | WRITES |
| `get_node` | Inspect a node by ID with all chunks, edges, and outcome history | READ-ONLY |
| `get_neighbors` | Return 1-hop graph topology of active connected nodes and edges | READ-ONLY |
| `search_nodes` | Keyword search across active node summaries with optional type filter | READ-ONLY |
| `merge_nodes` | Combine two distinct nodes, transfer chunks and outcomes, and deduplicate edges | DESTRUCTIVE |
| `archive_node` | Archive a node (`archived = 1`, `activation = 0`) so it stays in SQLite but is excluded from retrieval, search, exploration, and neighbor queries | WRITES |
| `get_framing` | Return verbatim framing directives (max 5) to answer before any substantive response | WRITES (records invocation trace) |
| `seed_framing` | Replace all framing directives (max 5) | DESTRUCTIVE |
| `bootstrap` | Guided first-run Q&A across 5 phases | WRITES |

## Configuration

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `THINKING_MCP_EMBEDDING_PROVIDER` | No | `voyage` | Embedding provider: `voyage`, `openai`, or `ollama` |
| `VOYAGE_API_KEY` | If provider is `voyage` | | Voyage AI API key for embeddings |
| `OPENAI_API_KEY` | If provider is `openai` | | OpenAI API key for embeddings |
| `OLLAMA_URL` | No | `http://localhost:11434` | Ollama endpoint; must use `https://` unless host is `localhost`, `127.0.0.1`, or `[::1]` |
| `ANTHROPIC_API_KEY` | Optional | | Used only for inline extraction when `capture` omits `nodeType` |
| `THINKING_MCP_DB_PATH` | No | `~/.thinking-mcp/mind.db` | SQLite database file location |

Requires Node.js 24.7.0 or newer (enforced at startup).

## What leaves your machine

Embedding text is sent to your configured embedding provider (Voyage AI, OpenAI, or your local Ollama instance). Extraction text is sent to Anthropic only when `capture` is called without `nodeType` and `ANTHROPIC_API_KEY` is configured. Everything else remains in your local SQLite database. There is no telemetry and no analytics.

Every outbound HTTPS call uses TLS 1.3 with hybrid post-quantum key exchange (`X25519MLKEM768`), 256-bit symmetric ciphers (`TLS_AES_256_GCM_SHA384` or `TLS_CHACHA20_POLY1305_SHA256`), strict certificate verification, bounded timeouts and response body limits, and no classical fallback. Redirects are never followed, so API keys stay with the origin they were issued for.

## Limitations

Vector search runs brute-force cosine similarity over active stored embeddings in memory. This avoids running an external vector database and works well for personal graphs up to roughly 100K nodes, beyond which an external index is more appropriate.

Inline extraction relies on an LLM interpreting natural language and can misclassify weak evidence. The prompt caps extraction at 8 patterns per input and requires explicit evidence for `strong` confidence, and `correct` lets you override misclassifications directly.

SQLite persistence uses `sql.js` full-database atomic rename writes, which is designed for a single local MCP server process per database file rather than concurrent multi-writer access.

---

Built by [multimail.dev](https://multimail.dev)
