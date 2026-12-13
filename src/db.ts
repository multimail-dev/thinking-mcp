// @ts-ignore sql.js has no type declarations
import initSqlJs from "sql.js";
import * as fs from "fs";
import * as path from "path";
import { fileURLToPath } from "node:url";
import * as yaml from "js-yaml";
import { DB_PATH } from "./types.js";

const MODULE_DIR = path.dirname(fileURLToPath(import.meta.url));

export type Database = any;

const SCHEMA = `
CREATE TABLE IF NOT EXISTS chunks (
  id TEXT PRIMARY KEY,
  text TEXT NOT NULL,
  source_type TEXT NOT NULL DEFAULT 'capture'
    CHECK (source_type IN ('capture', 'transcript', 'bootstrap')),
  epistemic_tag TEXT NOT NULL DEFAULT 'assertion'
    CHECK (epistemic_tag IN ('assertion', 'hypothesis', 'speculation', 'quoting', 'rejected')),
  confidence TEXT NOT NULL DEFAULT 'tentative'
    CHECK (confidence IN ('strong', 'tentative', 'uncertain')),
  superseded_by TEXT REFERENCES chunks(id),
  created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS nodes (
  id TEXT PRIMARY KEY,
  type TEXT NOT NULL CHECK (type IN (
    'idea', 'question', 'project',
    'heuristic', 'value', 'mental_model', 'assumption', 'tension', 'preference'
  )),
  summary TEXT NOT NULL,
  confidence TEXT NOT NULL DEFAULT 'tentative'
    CHECK (confidence IN ('strong', 'tentative', 'uncertain')),
  activation REAL NOT NULL DEFAULT 1.0,
  archived INTEGER NOT NULL DEFAULT 0,
  first_seen TEXT NOT NULL DEFAULT (datetime('now')),
  last_accessed TEXT NOT NULL DEFAULT (datetime('now')),
  outcome_score REAL,
  created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS node_chunks (
  node_id TEXT NOT NULL REFERENCES nodes(id),
  chunk_id TEXT NOT NULL REFERENCES chunks(id),
  PRIMARY KEY (node_id, chunk_id)
);

CREATE TABLE IF NOT EXISTS edges (
  id TEXT PRIMARY KEY,
  type TEXT NOT NULL CHECK (type IN (
    'supports', 'contradicts', 'evolved_into', 'inspired_by',
    'depends_on', 'overrides', 'learned_from', 'scoped_by',
    'rejected', 'belongs_to', 'derived_from'
  )),
  source_node_id TEXT NOT NULL REFERENCES nodes(id),
  target_node_id TEXT NOT NULL REFERENCES nodes(id),
  weight REAL NOT NULL DEFAULT 1.0,
  created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS outcomes (
  id TEXT PRIMARY KEY,
  node_id TEXT NOT NULL REFERENCES nodes(id),
  outcome TEXT NOT NULL,
  score REAL NOT NULL,
  created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS embeddings (
  chunk_id TEXT PRIMARY KEY REFERENCES chunks(id),
  vector TEXT NOT NULL,
  model TEXT NOT NULL,
  dims INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS meta (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS framing (
  id TEXT PRIMARY KEY,
  question TEXT NOT NULL,
  rationale TEXT,
  priority INTEGER NOT NULL DEFAULT 0,
  version INTEGER NOT NULL DEFAULT 1,
  created_at TEXT NOT NULL DEFAULT (datetime('now')),
  updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS traces (
  id TEXT PRIMARY KEY,
  tool_name TEXT NOT NULL,
  query_text TEXT,
  node_ids_touched TEXT,
  agent_name TEXT,
  created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_nodes_type ON nodes(type);
CREATE INDEX IF NOT EXISTS idx_nodes_activation ON nodes(activation DESC);
CREATE INDEX IF NOT EXISTS idx_edges_source ON edges(source_node_id);
CREATE INDEX IF NOT EXISTS idx_edges_target ON edges(target_node_id);
CREATE INDEX IF NOT EXISTS idx_edges_type ON edges(type);
CREATE INDEX IF NOT EXISTS idx_outcomes_node ON outcomes(node_id);
CREATE INDEX IF NOT EXISTS idx_framing_priority ON framing(priority);
`;

function ensureDir(filePath: string) {
  const dir = path.dirname(filePath);
  if (!fs.existsSync(dir)) {
    fs.mkdirSync(dir, { recursive: true, mode: 0o700 });
  }
}

export let db: Database;
let activeDbPath = DB_PATH;

export function getDbPath(): string {
  return activeDbPath;
}

function migrateSchema() {
  const cols = queryAll("PRAGMA table_info(nodes)");
  const hasArchived = cols.some((row) => row[1] === "archived");
  if (!hasArchived) {
    db.run("ALTER TABLE nodes ADD COLUMN archived INTEGER NOT NULL DEFAULT 0");
    db.run("UPDATE nodes SET archived = 1 WHERE activation <= 0");
  }
  db.run("CREATE INDEX IF NOT EXISTS idx_nodes_archived ON nodes(archived)");
}

export async function initDb(dbPath: string = DB_PATH): Promise<Database> {
  activeDbPath = dbPath;
  const SQL = await initSqlJs();
  ensureDir(activeDbPath);
  if (fs.existsSync(activeDbPath)) {
    const buf = fs.readFileSync(activeDbPath);
    db = new SQL.Database(buf);
  } else {
    db = new SQL.Database();
  }
  db.run("PRAGMA foreign_keys = ON;");
  db.run(SCHEMA);
  migrateSchema();
  seedDefaultFraming();
  persistDb();
  return db;
}

/**
 * Seeds framing directives from framing.yaml if the framing table is empty.
 * framing.yaml ships with starter directives; users can replace them with their own.
 */
function seedDefaultFraming() {
  const existing = queryAll("SELECT COUNT(*) FROM framing");
  const count = (existing[0]?.[0] as number) || 0;
  if (count > 0) return;

  const candidates = [
    path.resolve(MODULE_DIR, "..", "framing.yaml"),
    path.resolve(MODULE_DIR, "..", "..", "framing.yaml"),
  ];
  const yamlPath = candidates.find((p) => fs.existsSync(p));
  if (!yamlPath) {
    console.warn("framing.yaml not found; use seed_framing to add directives.");
    return;
  }

  const raw = fs.readFileSync(yamlPath, "utf-8");
  const parsed = yaml.load(raw) as { directives?: Array<{ id: string; question: string; rationale?: string; priority: number; version?: number }> };
  if (!parsed?.directives?.length) return;

  for (const d of parsed.directives) {
    db.run(
      "INSERT INTO framing (id, question, rationale, priority, version) VALUES (?, ?, ?, ?, ?)",
      [d.id, d.question, d.rationale ?? null, d.priority, d.version ?? 1]
    );
  }
}

export function persistDb() {
  const data = db.export();
  const buffer = Buffer.from(data);
  const tmp = activeDbPath + ".tmp";
  ensureDir(activeDbPath);
  fs.writeFileSync(tmp, buffer, { mode: 0o600 });
  fs.chmodSync(tmp, 0o600);
  fs.renameSync(tmp, activeDbPath);
}

export function uuid(): string {
  return crypto.randomUUID();
}

export function now(): string {
  return new Date().toISOString().replace("T", " ").slice(0, 19);
}

/**
 * Parameterized multi-row read returning raw value tuples. Uses try/finally to
 * prevent stmt memory leaks if bind() or step() throws.
 */
export function queryAll(sql: string, params: unknown[] = []): unknown[][] {
  const stmt = db.prepare(sql);
  try {
    if (params.length > 0) stmt.bind(params);
    const rows: unknown[][] = [];
    while (stmt.step()) {
      rows.push(stmt.get());
    }
    return rows;
  } finally {
    stmt.free();
  }
}

/**
 * Parameterized single-row read. Uses try/finally to prevent stmt memory
 * leak if bind() throws. sql.js's exec() does not accept parameters;
 * use queryOne/queryAll/queryNodes for any read that takes variable input.
 */
export function queryOne(sql: string, params: unknown[] = []): Record<string, any> | null {
  const stmt = db.prepare(sql);
  try {
    if (params.length > 0) stmt.bind(params);
    return stmt.step() ? stmt.getAsObject() : null;
  } finally {
    stmt.free();
  }
}

export function queryScalar(sql: string, params: unknown[] = []): any {
  const row = queryOne(sql, params);
  return row ? Object.values(row)[0] : null;
}

export function getNode(nodeId: string): Record<string, unknown> | null {
  return queryOne("SELECT * FROM nodes WHERE id = ?", [nodeId]);
}

export function queryNodes(sql: string, params: unknown[] = []): Record<string, unknown>[] {
  const stmt = db.prepare(sql);
  try {
    if (params.length > 0) stmt.bind(params);
    const rows: Record<string, unknown>[] = [];
    while (stmt.step()) {
      rows.push(stmt.getAsObject() as Record<string, unknown>);
    }
    return rows;
  } finally {
    stmt.free();
  }
}

export function bumpActivation(nodeId: string) {
  db.run(
    "UPDATE nodes SET activation = MIN(activation + 0.1, 1.0), last_accessed = ? WHERE id = ? AND archived = 0",
    [now(), nodeId]
  );
}
