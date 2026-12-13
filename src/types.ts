import * as path from "path";
import * as os from "os";

export const NODE_TYPES = [
  "idea", "question", "project", "heuristic", "value", "mental_model", "assumption", "tension", "preference",
] as const;
export const EPISTEMIC_TAGS = ["assertion", "hypothesis", "speculation", "quoting", "rejected"] as const;
export const CONFIDENCE_LEVELS = ["strong", "tentative", "uncertain"] as const;
export const EDGE_TYPES = [
  "supports", "contradicts", "evolved_into", "inspired_by",
  "depends_on", "overrides", "learned_from", "scoped_by",
  "rejected", "belongs_to", "derived_from",
] as const;

export type NodeType = (typeof NODE_TYPES)[number];
export type EpistemicTag = (typeof EPISTEMIC_TAGS)[number];
export type Confidence = (typeof CONFIDENCE_LEVELS)[number];
export type EdgeType = (typeof EDGE_TYPES)[number];

export const VALID_NODE_TYPES = new Set<string>(NODE_TYPES);
export const VALID_EPISTEMIC_TAGS = new Set<string>(EPISTEMIC_TAGS);
export const VALID_CONFIDENCE = new Set<string>(CONFIDENCE_LEVELS);
export const VALID_EDGE_TYPES = new Set<string>(EDGE_TYPES);

export const DECAY_RATES: Record<string, number> = {
  value: 0.98, assumption: 0.98,
  heuristic: 0.96, mental_model: 0.96, preference: 0.96, tension: 0.96,
  idea: 0.93, question: 0.93, project: 0.93,
};

export interface ExtractedRelation {
  concept: string;
  edge_type: string;
}

export interface ExtractedPattern {
  text: string;
  type: string;
  confidence: string;
  epistemic: string;
  relates_to?: ExtractedRelation[];
}

export const DB_PATH = process.env.THINKING_MCP_DB_PATH
  || path.join(os.homedir(), ".thinking-mcp", "mind.db");
export const EMBEDDING_PROVIDER = process.env.THINKING_MCP_EMBEDDING_PROVIDER || "voyage";
export const VOYAGE_API_KEY = process.env.VOYAGE_API_KEY;
export const ANTHROPIC_API_KEY = process.env.ANTHROPIC_API_KEY;
export const OPENAI_API_KEY = process.env.OPENAI_API_KEY;
export const OLLAMA_URL = process.env.OLLAMA_URL || "http://localhost:11434";
