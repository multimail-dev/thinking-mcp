// Outbound HTTP transport for every provider call (Voyage, OpenAI, Anthropic, Ollama).
//
// Policy:
// - https:// only. http:// is allowed solely for loopback hosts, so the default
//   OLLAMA_URL (http://localhost:11434) works but a remote Ollama must use https.
// - TLS 1.3 only, and the only offered key-exchange group is the hybrid
//   post-quantum X25519MLKEM768. A server that cannot negotiate it fails the
//   handshake; there is no classical (X25519 / P-256 / P-384) fallback.
// - Redirects are not followed (the 3xx response is returned as-is), so an API
//   key is never forwarded to another origin.
//
// All crypto is Node's OpenSSL via node:https. X25519MLKEM768 needs OpenSSL 3.5+,
// bundled since Node 24.5; engines.node is >=24.7.0.

import http from "node:http";
import https from "node:https";

export const PQ_TLS_OPTIONS = {
  minVersion: "TLSv1.3",
  maxVersion: "TLSv1.3",
  ecdhCurve: "X25519MLKEM768",
} as const;

const LOOPBACK_HOSTS = new Set(["localhost", "127.0.0.1", "[::1]"]);

export function isAllowedUrl(input: string | URL): boolean {
  let url: URL;
  try {
    url = new URL(input);
  } catch {
    return false;
  }
  if (url.protocol === "https:") return true;
  return url.protocol === "http:" && LOOPBACK_HOSTS.has(url.hostname);
}

export function assertAllowedUrl(input: string | URL, label = "URL"): URL {
  if (!isAllowedUrl(input)) {
    throw new Error(
      `${label} must use https:// (http:// is allowed only for localhost, 127.0.0.1 or [::1]): ${String(input)}`,
    );
  }
  return new URL(input);
}

export interface SecureFetchInit {
  method?: string;
  headers?: Record<string, string>;
  body?: string;
}

const NULL_BODY_STATUSES = new Set([204, 205, 304]);

/**
 * fetch()-shaped client that enforces the transport policy above.
 * `ca` exists only so tests can trust a self-signed loopback certificate; it
 * cannot relax the protocol or key-exchange settings.
 */
export async function secureFetch(
  input: string | URL,
  init: SecureFetchInit = {},
  tlsTrust: { ca?: string | Buffer } = {},
): Promise<Response> {
  const url = assertAllowedUrl(input);
  const isHttps = url.protocol === "https:";
  const options: https.RequestOptions = {
    method: init.method ?? "GET",
    headers: init.headers,
    ...(isHttps ? { ...PQ_TLS_OPTIONS, ca: tlsTrust.ca } : {}),
  };

  return new Promise((resolve, reject) => {
    const req = (isHttps ? https : http).request(url, options, (res) => {
      const chunks: Buffer[] = [];
      res.on("data", (chunk: Buffer) => chunks.push(chunk));
      res.on("error", reject);
      res.on("end", () => {
        const headers = new Headers();
        for (const [name, value] of Object.entries(res.headers)) {
          if (value === undefined) continue;
          for (const v of Array.isArray(value) ? value : [value]) headers.append(name, v);
        }
        const status = res.statusCode ?? 0;
        resolve(
          new Response(NULL_BODY_STATUSES.has(status) ? null : Buffer.concat(chunks), {
            status,
            statusText: res.statusMessage,
            headers,
          }),
        );
      });
    });
    req.on("error", reject);
    req.end(init.body);
  });
}
