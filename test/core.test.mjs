// Core DB, SQL parameterization, archive/merge/outcome, Ollama URL, and MCP stdio tests.
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { mkdtempSync, rmSync, statSync } from "node:fs";
import http from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, before, describe, test } from "node:test";
import initSqlJs from "sql.js";

// Deterministic mock Ollama embedding server on loopback so capture/retrieval
// tests run completely offline without external API calls.
const EMBED_DIMS = 4;
function fakeEmbed(text) {
  const lower = String(text).toLowerCase();
  const vec = [0.1, 0.1, 0.1, 0.1];
  if (lower.includes("alpha") || lower.includes("security") || lower.includes("architecture")) vec[0] += 1.0;
  if (lower.includes("beta") || lower.includes("speed") || lower.includes("latency")) vec[1] += 1.0;
  if (lower.includes("gamma") || lower.includes("tension") || lower.includes("conflict")) vec[2] += 1.0;
  if (lower.includes("delta") || lower.includes("quote") || lower.includes("inject")) vec[3] += 1.0;
  const norm = Math.hypot(...vec);
  return vec.map((v) => v / norm);
}

let ollamaServer;
let ollamaUrl;
let tempDir;
let dbModule;
let embedModule;
let toolsModule;

before(async () => {
  tempDir = mkdtempSync(join(tmpdir(), "thinking-mcp-core-"));
  ollamaServer = http.createServer((req, res) => {
    let body = "";
    req.on("data", (c) => (body += c));
    req.on("end", () => {
      if (req.url !== "/api/embeddings") {
        res.writeHead(404);
        res.end("not found");
        return;
      }
      const { prompt } = JSON.parse(body);
      res.writeHead(200, { "content-type": "application/json" });
      res.end(JSON.stringify({ embedding: fakeEmbed(prompt) }));
    });
  });
  await new Promise((resolve) => ollamaServer.listen(0, "127.0.0.1", resolve));
  const port = ollamaServer.address().port;
  // Include a trailing slash intentionally to verify URL normalization end-to-end.
  ollamaUrl = `http://127.0.0.1:${port}/`;

  process.env.THINKING_MCP_EMBEDDING_PROVIDER = "ollama";
  process.env.OLLAMA_URL = ollamaUrl;
  process.env.THINKING_MCP_DB_PATH = join(tempDir, "nested", "mind.db");
  delete process.env.ANTHROPIC_API_KEY;

  dbModule = await import("../dist/db.js");
  embedModule = await import("../dist/embed.js");
  toolsModule = await import("../dist/tools.js");
});

after(() => {
  ollamaServer?.close();
  if (tempDir) rmSync(tempDir, { recursive: true, force: true });
});

async function freshDb(name) {
  const p = join(tempDir, name, "mind.db");
  await dbModule.initDb(p);
  toolsModule.invalidatePageRankCache();
  return p;
}

function insertNodeWithEmbedding({ id, type, summary, confidence = "tentative", activation = 1.0, lastAccessed, vec }) {
  const chunkId = `chunk-${id}`;
  const ts = lastAccessed ?? dbModule.now();
  dbModule.db.run(
    "INSERT INTO chunks (id, text, source_type, epistemic_tag, confidence) VALUES (?, ?, 'capture', 'assertion', ?)",
    [chunkId, summary, confidence],
  );
  dbModule.db.run(
    "INSERT INTO nodes (id, type, summary, confidence, activation, last_accessed) VALUES (?, ?, ?, ?, ?, ?)",
    [id, type, summary, confidence, activation, ts],
  );
  dbModule.db.run("INSERT INTO node_chunks (node_id, chunk_id) VALUES (?, ?)", [id, chunkId]);
  dbModule.db.run(
    "INSERT INTO embeddings (chunk_id, vector, model, dims) VALUES (?, ?, 'mock', ?)",
    [chunkId, JSON.stringify(vec ?? fakeEmbed(summary)), EMBED_DIMS],
  );
}

describe("Fresh DB startup, framing seed, permissions, and legacy migration", () => {
  test("initializes fresh DB, seeds framing.yaml directives, and sets 0700/0600 permissions", async () => {
    const dbPath = await freshDb("fresh-seed");
    const rows = dbModule.queryAll("SELECT id, question, priority FROM framing ORDER BY priority ASC");
    assert.equal(rows.length, 3);
    assert.deepEqual(
      rows.map((r) => r[0]),
      ["goal_clarity", "second_order", "reversal_cost"],
    );

    const dirMode = statSync(join(tempDir, "fresh-seed")).mode & 0o777;
    const fileMode = statSync(dbPath).mode & 0o777;
    assert.equal(dirMode, 0o700);
    assert.equal(fileMode, 0o600);
  });

  test("migrates legacy DB without archived column and marks activation <= 0 as archived", async () => {
    const SQL = await initSqlJs();
    const legacy = new SQL.Database();
    legacy.run(`
      CREATE TABLE nodes (
        id TEXT PRIMARY KEY,
        type TEXT NOT NULL,
        summary TEXT NOT NULL,
        confidence TEXT NOT NULL DEFAULT 'tentative',
        activation REAL NOT NULL DEFAULT 1.0,
        first_seen TEXT NOT NULL DEFAULT (datetime('now')),
        last_accessed TEXT NOT NULL DEFAULT (datetime('now')),
        outcome_score REAL,
        created_at TEXT NOT NULL DEFAULT (datetime('now'))
      );
      INSERT INTO nodes (id, type, summary, activation) VALUES ('active-1', 'heuristic', 'keep me', 1.0);
      INSERT INTO nodes (id, type, summary, activation) VALUES ('legacy-archived', 'heuristic', 'drop me', 0.0);
    `);
    const legacyDir = join(tempDir, "legacy");
    const legacyPath = join(legacyDir, "mind.db");
    const { mkdirSync, writeFileSync } = await import("node:fs");
    mkdirSync(legacyDir, { recursive: true });
    writeFileSync(legacyPath, Buffer.from(legacy.export()));

    await dbModule.initDb(legacyPath);
    const active = dbModule.getNode("active-1");
    const archived = dbModule.getNode("legacy-archived");
    assert.equal(active.archived, 0);
    assert.equal(archived.archived, 1);
  });

  test("boots dist/index.js over stdio MCP and responds to initialize, ping, get_framing, and Zod schema validation", async () => {
    const stdioDir = join(tempDir, "stdio-boot");
    const stdioDb = join(stdioDir, "mind.db");

    const child = spawn(process.execPath, ["dist/index.js"], {
      env: {
        ...process.env,
        THINKING_MCP_DB_PATH: stdioDb,
        THINKING_MCP_EMBEDDING_PROVIDER: "ollama",
        OLLAMA_URL: ollamaUrl,
      },
      stdio: ["pipe", "pipe", "pipe"],
    });

    let stderr = "";
    child.stderr.on("data", (d) => (stderr += String(d)));

    const pending = new Map();
    let buf = "";
    child.stdout.on("data", (chunk) => {
      buf += String(chunk);
      let nl;
      while ((nl = buf.indexOf("\n")) !== -1) {
        const line = buf.slice(0, nl).trim();
        buf = buf.slice(nl + 1);
        if (!line) continue;
        const msg = JSON.parse(line);
        if (msg.id !== undefined && pending.has(msg.id)) {
          pending.get(msg.id)(msg);
          pending.delete(msg.id);
        }
      }
    });

    const rpc = (id, method, params) =>
      new Promise((resolve, reject) => {
        const timer = setTimeout(() => reject(new Error(`RPC ${method} timed out. stderr: ${stderr}`)), 10_000);
        pending.set(id, (msg) => {
          clearTimeout(timer);
          resolve(msg);
        });
        child.stdin.write(JSON.stringify({ jsonrpc: "2.0", id, method, params }) + "\n");
      });

    try {
      const initRes = await rpc(1, "initialize", {
        protocolVersion: "2024-11-05",
        capabilities: {},
        clientInfo: { name: "test-client", version: "1.0.0" },
      });
      assert.ok(initRes.result?.serverInfo?.name === "thinking-mcp", `unexpected init: ${JSON.stringify(initRes)}`);

      child.stdin.write(JSON.stringify({ jsonrpc: "2.0", method: "notifications/initialized" }) + "\n");

      const pingRes = await rpc(2, "tools/call", { name: "ping", arguments: {} });
      assert.match(pingRes.result.content[0].text, /thinking-mcp online\. 0 nodes/);

      const framingRes = await rpc(3, "tools/call", { name: "get_framing", arguments: {} });
      const framingPayload = JSON.parse(framingRes.result.content[0].text);
      assert.equal(framingPayload.count, 3);
      assert.ok(framingPayload.trace_id);

      // Zod strict enum/range rejection: invalid nodeType and out-of-range score
      const badCapture = await rpc(4, "tools/call", {
        name: "capture",
        arguments: { text: "hello", nodeType: "not_a_real_type" },
      });
      assert.ok(badCapture.error || badCapture.result?.isError, "invalid nodeType must be rejected");

      const badScore = await rpc(5, "tools/call", {
        name: "record_outcome",
        arguments: { node_id: "x", outcome: "too high", score: 5.0 },
      });
      assert.ok(badScore.error || badScore.result?.isError, "out-of-range score must be rejected");
    } finally {
      child.stdin.end();
      await new Promise((resolve) => child.once("exit", resolve));
    }
    assert.equal(stderr.includes("ReferenceError"), false, `unexpected stderr: ${stderr}`);
  });
});

describe("SQL parameterization & injection resistance", () => {
  test("handles quote and SQL injection payloads safely across queryAll and tools", async () => {
    await freshDb("sqli");
    const evilId = "node' OR '1'='1";
    const dropId = "x'); DROP TABLE nodes; --";

    insertNodeWithEmbedding({
      id: evilId,
      type: "heuristic",
      summary: "alpha security rule with ' quotes and ); DROP TABLE nodes; --",
      vec: fakeEmbed("alpha security"),
    });
    insertNodeWithEmbedding({
      id: dropId,
      type: "tension",
      summary: "gamma tension with ' OR '1'='1 payload",
      vec: fakeEmbed("gamma tension"),
    });
    dbModule.db.run(
      "INSERT INTO edges (id, type, source_node_id, target_node_id, weight) VALUES (?, 'supports', ?, ?, 0.9)",
      ["e-sqli", evilId, dropId],
    );

    // queryAll with empty params and with malicious bound params
    assert.equal(dbModule.queryAll("SELECT COUNT(*) FROM nodes")[0][0], 2);
    assert.equal(dbModule.queryAll("SELECT id FROM nodes WHERE id = ?", [evilId]).length, 1);
    assert.equal(dbModule.queryAll("SELECT id FROM nodes WHERE id = ?", ["' OR '1'='1"]).length, 0);

    // hubDampen & read/write tools with quote-bearing node IDs
    assert.equal(embedModule.hubDampen(evilId, 0.5), 0.5);

    const nodeJson = JSON.parse(toolsModule.toolGetNode(evilId));
    assert.equal(nodeJson.node.id, evilId);
    assert.equal(nodeJson.chunks.length, 1);
    assert.equal(nodeJson.edges.length, 1);

    const neighborsJson = JSON.parse(toolsModule.toolGetNeighbors(evilId));
    assert.equal(neighborsJson.neighbors.length, 1);
    assert.equal(neighborsJson.neighbors[0].id, dropId);

    const thinkJson = JSON.parse(await toolsModule.toolWhatDoIThink("alpha ' OR '1'='1"));
    assert.ok(thinkJson.node_count >= 1);

    const connectJson = JSON.parse(await toolsModule.toolWhatConnects("alpha security", "gamma tension"));
    assert.ok(Array.isArray(connectJson.bridges));

    const tensionsJson = JSON.parse(await toolsModule.toolWhatTensionsExist("gamma ' OR '1'='1"));
    assert.equal(tensionsJson.explicit_tensions.length, 1);

    const uncertainJson = JSON.parse(await toolsModule.toolWhereAmIUncertain("alpha ' OR '1'='1"));
    assert.ok(uncertainJson.tentative.length >= 1);

    const decideJson = JSON.parse(await toolsModule.toolHowWouldUserDecide("alpha security"));
    assert.ok(decideJson.reasoning_inputs.heuristic.length >= 1);

    const changedJson = JSON.parse(await toolsModule.toolWhatHasChanged("alpha security"));
    assert.ok(changedJson.timeline.length >= 1);

    const correctOut = await toolsModule.toolCorrect(evilId, "alpha updated ' summary", "strong");
    assert.match(correctOut, /^Corrected node/);

    const outcomeOut = toolsModule.toolRecordOutcome(evilId, "worked with ' quotes", 0.8);
    assert.match(outcomeOut, /^Recorded outcome/);

    // Verify nodes table is intact and still has exactly 2 rows.
    assert.equal(dbModule.queryAll("SELECT COUNT(*) FROM nodes")[0][0], 2);
  });
});

describe("archive_node behavior", () => {
  test("hides archived nodes from all retrieval/search/exploration/neighbor queries and does not resurrect them", async () => {
    await freshDb("archive");

    const oldTimestamp = "2024-01-01 00:00:00";
    insertNodeWithEmbedding({
      id: "keep-node",
      type: "heuristic",
      summary: "alpha security active rule",
      confidence: "tentative",
      activation: 1.0,
      vec: fakeEmbed("alpha security"),
    });
    insertNodeWithEmbedding({
      id: "arch-node",
      type: "tension",
      summary: "alpha security archived tension",
      confidence: "uncertain",
      activation: 0.4,
      lastAccessed: oldTimestamp,
      vec: fakeEmbed("alpha security"),
    });
    insertNodeWithEmbedding({
      id: "arch-assumption",
      type: "assumption",
      summary: "alpha security archived assumption",
      confidence: "uncertain",
      activation: 0.4,
      lastAccessed: oldTimestamp,
      vec: fakeEmbed("alpha security"),
    });
    dbModule.db.run(
      "INSERT INTO edges (id, type, source_node_id, target_node_id, weight) VALUES ('e1', 'contradicts', 'keep-node', 'arch-node', 0.9)",
    );

    const archiveRes = toolsModule.toolArchiveNode("arch-node");
    assert.match(archiveRes, /^Archived node arch-node/);
    toolsModule.toolArchiveNode("arch-assumption");

    const archivedRow = dbModule.getNode("arch-node");
    assert.equal(archivedRow.archived, 1);
    assert.equal(archivedRow.activation, 0);

    // decayedActivation returns 0 for activation <= 0, and bumpActivation refuses to resurrect.
    assert.equal(embedModule.decayedActivation(0, oldTimestamp, "tension"), 0);
    assert.equal(embedModule.decayedActivation(-1, oldTimestamp, "tension"), 0);
    dbModule.bumpActivation("arch-node");
    assert.equal(dbModule.getNode("arch-node").activation, 0);

    // search_nodes
    const searchRes = JSON.parse(toolsModule.toolSearchNodes("alpha security"));
    assert.deepEqual(searchRes.nodes.map((n) => n.id), ["keep-node"]);

    // what_do_i_think (also bumps activation on returned nodes; must not touch arch-node)
    const thinkRes = JSON.parse(await toolsModule.toolWhatDoIThink("alpha security"));
    assert.deepEqual(thinkRes.positions.map((p) => p.summary), ["alpha security active rule"]);
    assert.equal(dbModule.getNode("arch-node").activation, 0);

    // what_connects
    const connectRes = JSON.parse(await toolsModule.toolWhatConnects("alpha security", "alpha security"));
    assert.equal(connectRes.bridges.some((b) => b.id === "arch-node"), false);

    // what_tensions_exist
    const tensionsRes = JSON.parse(await toolsModule.toolWhatTensionsExist());
    assert.equal(tensionsRes.explicit_tensions.length, 0);
    assert.equal(tensionsRes.contradictions.length, 0);
    assert.equal(tensionsRes.weak_assumptions.length, 0);

    // where_am_i_uncertain
    const uncertainRes = JSON.parse(await toolsModule.toolWhereAmIUncertain());
    assert.equal(uncertainRes.uncertain.length, 0);
    assert.equal(uncertainRes.tentative.some((n) => n.summary.includes("archived")), false);

    // suggest_exploration (must NOT surface archived low-activation nodes)
    const exploreRes = JSON.parse(await toolsModule.toolSuggestExploration("alpha security"));
    assert.equal(exploreRes.forgotten_but_relevant.some((n) => n.id === "arch-node" || n.id === "arch-assumption"), false);

    // how_would_user_decide
    const decideRes = JSON.parse(await toolsModule.toolHowWouldUserDecide("alpha security"));
    assert.equal(JSON.stringify(decideRes).includes("archived"), false);

    // what_has_changed
    const changedRes = JSON.parse(await toolsModule.toolWhatHasChanged("alpha security"));
    assert.equal(changedRes.timeline.some((n) => n.summary.includes("archived")), false);

    // get_neighbors
    const neighborsRes = JSON.parse(toolsModule.toolGetNeighbors("keep-node"));
    assert.equal(neighborsRes.neighbors.length, 0);
    assert.equal(neighborsRes.edges.length, 0);
  });
});

describe("merge_nodes, record_outcome EMA, and OLLAMA_URL normalization", () => {
  test("merge_nodes(id, id) returns an error without deleting the node", async () => {
    await freshDb("merge-self");
    insertNodeWithEmbedding({ id: "solo", type: "heuristic", summary: "alpha solo node" });

    const out = toolsModule.toolMergeNodes("solo", "solo");
    assert.match(out, /^Error: cannot merge node solo with itself/);
    assert.ok(dbModule.getNode("solo"), "self-merge must not delete the node");
    assert.equal(dbModule.queryAll("SELECT COUNT(*) FROM node_chunks WHERE node_id = ?", ["solo"])[0][0], 1);
  });

  test("merge_nodes deduplicates parallel edges and drops self-loops", async () => {
    await freshDb("merge-dedup");
    insertNodeWithEmbedding({ id: "keep", type: "heuristic", summary: "keep heuristic" });
    insertNodeWithEmbedding({ id: "dup", type: "heuristic", summary: "duplicate heuristic" });
    insertNodeWithEmbedding({ id: "other", type: "value", summary: "shared neighbor" });

    // Both keep and dup point to other with the same edge type, plus an edge between keep and dup.
    dbModule.db.run("INSERT INTO edges (id, type, source_node_id, target_node_id, weight) VALUES ('e-keep', 'derived_from', 'keep', 'other', 0.9)");
    dbModule.db.run("INSERT INTO edges (id, type, source_node_id, target_node_id, weight) VALUES ('e-dup', 'derived_from', 'dup', 'other', 0.8)");
    dbModule.db.run("INSERT INTO edges (id, type, source_node_id, target_node_id, weight) VALUES ('e-between', 'supports', 'keep', 'dup', 0.95)");

    const out = toolsModule.toolMergeNodes("keep", "dup");
    assert.match(out, /^Merged /);
    assert.equal(dbModule.getNode("dup"), null);

    const edges = dbModule.queryNodes("SELECT * FROM edges");
    assert.equal(edges.length, 1);
    assert.equal(edges[0].type, "derived_from");
    assert.equal(edges[0].source_node_id, "keep");
    assert.equal(edges[0].target_node_id, "other");
  });

  test("record_outcome sets score directly when outcome_score is null, and EMA-blends when outcome_score is 0", async () => {
    await freshDb("outcome-ema");
    insertNodeWithEmbedding({ id: "n1", type: "heuristic", summary: "test ema node" });

    // First outcome when outcome_score is NULL -> exact score (0.0)
    toolsModule.toolRecordOutcome("n1", "neutral first outcome", 0.0);
    assert.equal(dbModule.getNode("n1").outcome_score, 0);

    // Second outcome when outcome_score is 0.0 (NOT null!) -> 0.0 * 0.7 + 1.0 * 0.3 = 0.3
    toolsModule.toolRecordOutcome("n1", "great second outcome", 1.0);
    const updated = dbModule.getNode("n1").outcome_score;
    assert.ok(Math.abs(updated - 0.3) < 1e-9, `expected 0.3 via EMA from 0, got ${updated}`);
  });

  test("normalizes OLLAMA_URL trailing slashes cleanly", async () => {
    assert.equal(
      embedModule.ollamaEmbeddingsUrl("http://localhost:11434"),
      "http://localhost:11434/api/embeddings",
    );
    assert.equal(
      embedModule.ollamaEmbeddingsUrl("http://localhost:11434/"),
      "http://localhost:11434/api/embeddings",
    );
    assert.equal(
      embedModule.ollamaEmbeddingsUrl("https://ollama.example.com///"),
      "https://ollama.example.com/api/embeddings",
    );

    // End-to-end capture against mock Ollama server configured with trailing slash
    await freshDb("ollama-e2e");
    const captureOut = await toolsModule.toolCapture("alpha architecture rule", "heuristic", "assertion", "strong");
    assert.match(captureOut, /^Captured as heuristic/);
  });

  test("preserves OLLAMA_URL path prefixes with or without trailing slashes", async () => {
    assert.equal(
      embedModule.ollamaEmbeddingsUrl("https://host/ollama"),
      "https://host/ollama/api/embeddings",
    );
    assert.equal(
      embedModule.ollamaEmbeddingsUrl("https://host/ollama/"),
      "https://host/ollama/api/embeddings",
    );
    assert.equal(
      embedModule.ollamaEmbeddingsUrl("https://host/ollama///"),
      "https://host/ollama/api/embeddings",
    );
    assert.equal(
      embedModule.ollamaEmbeddingsUrl("https://host/proxy/ollama"),
      "https://host/proxy/ollama/api/embeddings",
    );
    assert.equal(
      embedModule.ollamaEmbeddingsUrl("https://host/proxy/ollama/"),
      "https://host/proxy/ollama/api/embeddings",
    );
    assert.equal(
      embedModule.ollamaEmbeddingsUrl("http://localhost:11434/ollama"),
      "http://localhost:11434/ollama/api/embeddings",
    );
    assert.equal(
      embedModule.ollamaEmbeddingsUrl("http://[::1]:11434/ollama/"),
      "http://[::1]:11434/ollama/api/embeddings",
    );

    // End-to-end: mock Ollama mounted behind /ollama prefix (404s on /api/embeddings).
    const seenPaths = [];
    const prefixedServer = http.createServer((req, res) => {
      seenPaths.push(req.url);
      let body = "";
      req.on("data", (c) => (body += c));
      req.on("end", () => {
        if (req.url !== "/ollama/api/embeddings") {
          res.writeHead(404);
          res.end("not found");
          return;
        }
        const { prompt } = JSON.parse(body);
        res.writeHead(200, { "content-type": "application/json" });
        res.end(JSON.stringify({ embedding: fakeEmbed(prompt) }));
      });
    });
    await new Promise((resolve) => prefixedServer.listen(0, "127.0.0.1", resolve));
    const port = prefixedServer.address().port;

    try {
      for (const [label, suffix] of [["no-slash", "/ollama"], ["with-slash", "/ollama/"]]) {
        const prefixDb = join(tempDir, `ollama-prefix-${label}`, "mind.db");
        const child = spawn(process.execPath, ["dist/index.js"], {
          env: {
            ...process.env,
            THINKING_MCP_DB_PATH: prefixDb,
            THINKING_MCP_EMBEDDING_PROVIDER: "ollama",
            OLLAMA_URL: `http://127.0.0.1:${port}${suffix}`,
          },
          stdio: ["pipe", "pipe", "pipe"],
        });

        let stderr = "";
        child.stderr.on("data", (d) => (stderr += String(d)));

        const pending = new Map();
        let buf = "";
        child.stdout.on("data", (chunk) => {
          buf += String(chunk);
          let nl;
          while ((nl = buf.indexOf("\n")) !== -1) {
            const line = buf.slice(0, nl).trim();
            buf = buf.slice(nl + 1);
            if (!line) continue;
            const msg = JSON.parse(line);
            if (msg.id !== undefined && pending.has(msg.id)) {
              pending.get(msg.id)(msg);
              pending.delete(msg.id);
            }
          }
        });

        const rpc = (id, method, params) =>
          new Promise((resolve, reject) => {
            const timer = setTimeout(() => reject(new Error(`RPC ${method} timed out. stderr: ${stderr}`)), 10_000);
            pending.set(id, (msg) => {
              clearTimeout(timer);
              resolve(msg);
            });
            child.stdin.write(JSON.stringify({ jsonrpc: "2.0", id, method, params }) + "\n");
          });

        try {
          await rpc(1, "initialize", {
            protocolVersion: "2024-11-05",
            capabilities: {},
            clientInfo: { name: "test-client", version: "1.0.0" },
          });
          child.stdin.write(JSON.stringify({ jsonrpc: "2.0", method: "notifications/initialized" }) + "\n");

          const captureRes = await rpc(2, "tools/call", {
            name: "capture",
            arguments: {
              text: "alpha prefix architecture heuristic",
              nodeType: "heuristic",
              epistemic: "assertion",
              confidence: "strong",
            },
          });
          const captureText = captureRes.result?.content?.[0]?.text ?? "";
          assert.match(captureText, /^Captured as heuristic/, `capture failed (${label}): ${captureText}`);
          const nodeMatch = captureText.match(/Node: ([^.\s]+)\./);
          assert.ok(nodeMatch, `expected node ID in capture output (${label}): ${captureText}`);

          const correctRes = await rpc(3, "tools/call", {
            name: "correct",
            arguments: {
              node_id: nodeMatch[1],
              new_summary: "alpha prefix corrected heuristic",
              confidence: "strong",
            },
          });
          const correctText = correctRes.result?.content?.[0]?.text ?? "";
          assert.match(correctText, /^Corrected node/, `correct failed (${label}): ${correctText}`);

          const queryRes = await rpc(4, "tools/call", {
            name: "what_do_i_think",
            arguments: { topic: "alpha prefix corrected" },
          });
          const queryText = queryRes.result?.content?.[0]?.text ?? "";
          assert.equal(queryText.includes("failed to generate embedding"), false, `query failed (${label}): ${queryText}`);
          const queryJson = JSON.parse(queryText);
          assert.ok(queryJson.node_count >= 1, `expected captured node in query (${label})`);
        } finally {
          child.stdin.end();
          await new Promise((resolve) => child.once("exit", resolve));
        }
      }
    } finally {
      prefixedServer.close();
    }

    assert.ok(seenPaths.length >= 6, `expected at least 6 embedding requests, saw ${seenPaths.length}`);
    assert.ok(seenPaths.every((p) => p === "/ollama/api/embeddings"), `unexpected request paths: ${seenPaths.join(", ")}`);
  });

  test("merge_nodes preserves archived activation=0 invariant and rolls back atomically on SQL failure", async () => {
    await freshDb("merge-tx-archived");
    insertNodeWithEmbedding({ id: "keep-arch", type: "heuristic", summary: "archived keep", activation: 1.0 });
    insertNodeWithEmbedding({ id: "merge-act", type: "heuristic", summary: "active merge", activation: 1.0 });
    toolsModule.toolArchiveNode("keep-arch");

    // Merging an active node into an archived keep node must keep activation at 0.0.
    const out = toolsModule.toolMergeNodes("keep-arch", "merge-act");
    assert.match(out, /^Merged /);
    const kept = dbModule.getNode("keep-arch");
    assert.equal(kept.archived, 1);
    assert.equal(kept.activation, 0);

    // Transactional rollback: force a mid-merge failure on DELETE FROM nodes.
    insertNodeWithEmbedding({ id: "tx-keep", type: "heuristic", summary: "tx keep", activation: 0.5 });
    insertNodeWithEmbedding({ id: "tx-merge", type: "heuristic", summary: "tx merge", activation: 0.9 });
    dbModule.db.run(
      "INSERT INTO edges (id, type, source_node_id, target_node_id, weight) VALUES ('e-tx', 'supports', 'tx-merge', 'tx-keep', 0.9)",
    );
    dbModule.db.run(
      "CREATE TRIGGER fail_tx_merge_delete BEFORE DELETE ON nodes WHEN OLD.id = 'tx-merge' BEGIN SELECT RAISE(ABORT, 'simulated merge failure'); END;",
    );

    assert.throws(() => toolsModule.toolMergeNodes("tx-keep", "tx-merge"), /simulated merge failure/);

    // Verify full rollback: both nodes, original activation, chunks, and edge remain untouched.
    assert.ok(dbModule.getNode("tx-merge"), "tx-merge must still exist after rollback");
    assert.equal(dbModule.getNode("tx-keep").activation, 0.5);
    assert.equal(dbModule.queryAll("SELECT COUNT(*) FROM node_chunks WHERE node_id = ?", ["tx-merge"])[0][0], 1);
    assert.equal(dbModule.queryAll("SELECT COUNT(*) FROM edges WHERE id = 'e-tx' AND source_node_id = 'tx-merge'")[0][0], 1);
  });

  test("correct preserves archived activation=0 invariant while boosting active nodes", async () => {
    await freshDb("correct-archived");
    insertNodeWithEmbedding({ id: "c-arch", type: "heuristic", summary: "archived rule", activation: 1.0 });
    insertNodeWithEmbedding({ id: "c-act", type: "heuristic", summary: "active rule", activation: 1.0 });
    toolsModule.toolArchiveNode("c-arch");

    await toolsModule.toolCorrect("c-arch", "corrected archived rule", "strong");
    const archAfter = dbModule.getNode("c-arch");
    assert.equal(archAfter.archived, 1);
    assert.equal(archAfter.activation, 0);
    assert.equal(archAfter.summary, "corrected archived rule");

    await toolsModule.toolCorrect("c-act", "corrected active rule");
    const actAfter = dbModule.getNode("c-act");
    assert.equal(actAfter.archived, 0);
    assert.equal(actAfter.activation, 3.0);
  });

  test("record_outcome only counts active neighbors actually updated in propagation", async () => {
    await freshDb("outcome-prop-archived");
    insertNodeWithEmbedding({ id: "src", type: "heuristic", summary: "source rule" });
    insertNodeWithEmbedding({ id: "nbr-act", type: "value", summary: "active neighbor" });
    insertNodeWithEmbedding({ id: "nbr-arch", type: "value", summary: "archived neighbor" });
    dbModule.db.run("INSERT INTO edges (id, type, source_node_id, target_node_id, weight) VALUES ('e-act', 'supports', 'src', 'nbr-act', 0.9)");
    dbModule.db.run("INSERT INTO edges (id, type, source_node_id, target_node_id, weight) VALUES ('e-arch', 'supports', 'src', 'nbr-arch', 0.9)");
    toolsModule.toolArchiveNode("nbr-arch");

    const msg1 = toolsModule.toolRecordOutcome("src", "positive outcome", 1.0);
    assert.match(msg1, /Propagated to 1 neighbor\(s\)\./);
    assert.ok(dbModule.getNode("nbr-act").outcome_score > 0);
    assert.equal(dbModule.getNode("nbr-arch").outcome_score, null);

    // Archive the remaining neighbor: should not report any propagation.
    toolsModule.toolArchiveNode("nbr-act");
    const msg2 = toolsModule.toolRecordOutcome("src", "second outcome", 0.5);
    assert.equal(msg2.includes("Propagated"), false, `expected no propagation count, got: ${msg2}`);
  });

  test("what_connects skips mixed-dimension embeddings without throwing", async () => {
    await freshDb("what-connects-dims");
    insertNodeWithEmbedding({
      id: "valid-bridge",
      type: "heuristic",
      summary: "alpha security and beta speed bridge",
      vec: fakeEmbed("alpha security beta speed"),
    });
    // Legacy node with mismatched 2-dimension embedding alongside 4-dimension current embeddings.
    insertNodeWithEmbedding({
      id: "legacy-2d",
      type: "heuristic",
      summary: "legacy mismatched dimension node",
      vec: [0.5, 0.5],
    });

    const out = JSON.parse(await toolsModule.toolWhatConnects("alpha security", "beta speed"));
    assert.ok(out.bridges.some((b) => b.id === "valid-bridge"), "valid bridge should still be returned");
    assert.equal(out.bridges.some((b) => b.id === "legacy-2d"), false);
  });
});
