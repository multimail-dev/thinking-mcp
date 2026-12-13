// Outbound HTTP transport for every provider call (Voyage, OpenAI, Anthropic, Ollama).
//
// Policy:
// - https:// only. http:// is allowed solely for loopback hosts, so the default
//   OLLAMA_URL (http://localhost:11434) works but a remote Ollama must use https.
// - TLS 1.3 only, 256-bit symmetric ciphers only (TLS_AES_256_GCM_SHA384 or
//   TLS_CHACHA20_POLY1305_SHA256), and the only offered key-exchange group is
//   the hybrid post-quantum X25519MLKEM768. A server that cannot negotiate it
//   fails the handshake; there is no classical (X25519 / P-256 / P-384) fallback.
// - Redirects are not followed (the 3xx response is returned as-is), so an API
//   key is never forwarded to another origin.
// - Requests enforce a bounded timeout and response body size cap.
//
// All crypto is Node's OpenSSL via node:https. X25519MLKEM768 needs OpenSSL 3.5+,
// bundled since Node 24.5; engines.node is >=24.7.0.

import http from "node:http";
import https from "node:https";

export const MIN_NODE_VERSION = [24, 7, 0] as const;

export function isSupportedNodeVersion(version: string): boolean {
  const parts = version.replace(/^v/, "").split(".").map((n) => Number.parseInt(n, 10));
  const [maj = 0, min = 0, patch = 0] = parts;
  const [reqMaj, reqMin, reqPatch] = MIN_NODE_VERSION;
  if (Number.isNaN(maj) || Number.isNaN(min) || Number.isNaN(patch)) return false;
  if (maj !== reqMaj) return maj > reqMaj;
  if (min !== reqMin) return min > reqMin;
  return patch >= reqPatch;
}

export function assertMinNodeVersion(version: string = process.versions.node): void {
  if (!isSupportedNodeVersion(version)) {
    throw new Error(
      `thinking-mcp requires Node.js >=${MIN_NODE_VERSION.join(".")} (for TLS 1.3 X25519MLKEM768 post-quantum key exchange). Found Node.js v${version}. Upgrade Node.js and retry.`,
    );
  }
}

export const PQ_TLS_OPTIONS = {
  minVersion: "TLSv1.3",
  maxVersion: "TLSv1.3",
  ecdhCurve: "X25519MLKEM768",
  ciphers: "TLS_AES_256_GCM_SHA384:TLS_CHACHA20_POLY1305_SHA256",
} as const;

export const DEFAULT_TIMEOUT_MS = 30_000;
export const DEFAULT_MAX_BYTES = 10 * 1024 * 1024;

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
  timeoutMs?: number;
  maxBytes?: number;
}

const NULL_BODY_STATUSES = new Set([204, 205, 304]);

/**
 * fetch()-shaped client that enforces the transport policy above.
 * `ca` exists only so tests can trust a self-signed loopback certificate; it
 * cannot relax the protocol, cipher, or key-exchange settings.
 */
export async function secureFetch(
  input: string | URL,
  init: SecureFetchInit = {},
  tlsTrust: { ca?: string | Buffer } = {},
): Promise<Response> {
  const url = assertAllowedUrl(input);
  const isHttps = url.protocol === "https:";
  const timeoutMs = init.timeoutMs ?? DEFAULT_TIMEOUT_MS;
  const maxBytes = init.maxBytes ?? DEFAULT_MAX_BYTES;

  const options: https.RequestOptions = {
    method: init.method ?? "GET",
    headers: init.headers,
    ...(isHttps ? { ...PQ_TLS_OPTIONS, rejectUnauthorized: true, ca: tlsTrust.ca } : {}),
  };

  return new Promise((resolve, reject) => {
    let settled = false;
    let timer: ReturnType<typeof setTimeout> | undefined;

    const cleanup = () => {
      if (timer !== undefined) {
        clearTimeout(timer);
        timer = undefined;
      }
    };

    const succeed = (response: Response) => {
      if (settled) return;
      settled = true;
      cleanup();
      resolve(response);
    };

    const fail = (err: unknown) => {
      if (settled) return;
      settled = true;
      cleanup();
      reject(err);
    };

    const req = (isHttps ? https : http).request(url, options, (res) => {
      const contentLength = res.headers["content-length"];
      if (contentLength !== undefined) {
        const declared = Number(Array.isArray(contentLength) ? contentLength[0] : contentLength);
        if (Number.isFinite(declared) && declared > maxBytes) {
          const err = new Error(`Response body exceeded limit of ${maxBytes} bytes`);
          res.destroy(err);
          req.destroy(err);
          fail(err);
          return;
        }
      }

      const chunks: Buffer[] = [];
      let totalBytes = 0;

      res.on("data", (chunk: Buffer) => {
        totalBytes += chunk.length;
        if (totalBytes > maxBytes) {
          const err = new Error(`Response body exceeded limit of ${maxBytes} bytes`);
          res.destroy(err);
          req.destroy(err);
          fail(err);
          return;
        }
        chunks.push(chunk);
      });

      res.on("error", fail);
      res.on("end", () => {
        if (settled) return;
        const headers = new Headers();
        for (const [name, value] of Object.entries(res.headers)) {
          if (value === undefined) continue;
          for (const v of Array.isArray(value) ? value : [value]) headers.append(name, v);
        }
        const status = res.statusCode ?? 0;
        succeed(
          new Response(NULL_BODY_STATUSES.has(status) ? null : Buffer.concat(chunks), {
            status,
            statusText: res.statusMessage,
            headers,
          }),
        );
      });
    });

    if (timeoutMs > 0) {
      timer = setTimeout(() => {
        const err = new Error(`Request timed out after ${timeoutMs}ms`);
        req.destroy(err);
        fail(err);
      }, timeoutMs);
    }

    req.on("error", fail);
    req.end(init.body);
  });
}
