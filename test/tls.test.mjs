// Transport policy tests. Run via `bun run test` (builds first, then node --test).
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import http from "node:http";
import https from "node:https";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, before, describe, test } from "node:test";
import tls from "node:tls";
import {
  PQ_TLS_OPTIONS,
  assertAllowedUrl,
  assertMinNodeVersion,
  isAllowedUrl,
  isSupportedNodeVersion,
  secureFetch,
} from "../dist/tls.js";

// Self-signed loopback cert using NIST P-384, generated per run so no key material is committed.
let key;
let cert;
before(() => {
  const dir = mkdtempSync(join(tmpdir(), "thinking-mcp-tls-"));
  execFileSync(
    "openssl",
    [
      "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:P-384",
      "-nodes", "-keyout", join(dir, "key.pem"), "-out", join(dir, "cert.pem"),
      "-days", "1", "-subj", "/CN=127.0.0.1",
      "-addext", "subjectAltName=IP:127.0.0.1",
    ],
    { stdio: "ignore" },
  );
  key = readFileSync(join(dir, "key.pem"));
  cert = readFileSync(join(dir, "cert.pem"));
  rmSync(dir, { recursive: true, force: true });
});

const servers = [];
after(() => {
  for (const s of servers) s.close();
});

async function listen(server) {
  servers.push(server);
  await new Promise((r) => server.listen(0, "127.0.0.1", r));
  return server.address().port;
}

async function startHttps(serverTls, handler) {
  const server = https.createServer(
    { key, cert, ...serverTls },
    handler ??
      ((_req, res) => {
        res.writeHead(200, { "content-type": "application/json" });
        res.end('{"ok":true}');
      }),
  );
  return `https://127.0.0.1:${await listen(server)}/v1/embeddings`;
}

describe("TLS 1.3 + X25519MLKEM768 + 256-bit cipher policy", () => {
  test("negotiates X25519MLKEM768 and a 256-bit cipher with a PQ-capable TLS 1.3 server", async () => {
    const url = new URL(await startHttps({ ecdhCurve: "X25519MLKEM768:X25519" }));
    const { protocol, group, cipher } = await new Promise((resolve, reject) => {
      const s = tls.connect(
        { host: url.hostname, port: Number(url.port), ca: cert, ...PQ_TLS_OPTIONS },
        () => {
          resolve({
            protocol: s.getProtocol(),
            group: s.getEphemeralKeyInfo().name,
            cipher: s.getCipher().name,
          });
          s.end();
        },
      );
      s.on("error", reject);
    });
    assert.equal(protocol, "TLSv1.3");
    assert.ok(
      cipher === "TLS_AES_256_GCM_SHA384" || cipher === "TLS_CHACHA20_POLY1305_SHA256",
      `expected 256-bit TLS 1.3 cipher, got ${cipher}`,
    );
    // Node 24.7.0 (OpenSSL 3.5.2) returns {} from getEphemeralKeyInfo() for the
    // hybrid group; newer releases name it. The next test proves the group on both.
    if (group !== undefined) assert.equal(group, "X25519MLKEM768");

    const res = await secureFetch(url, {}, { ca: cert });
    assert.equal(res.status, 200);
    assert.deepEqual(await res.json(), { ok: true });
  });

  test("completes a request against a server that offers only X25519MLKEM768", async () => {
    const url = await startHttps({ minVersion: "TLSv1.3", ecdhCurve: "X25519MLKEM768" });
    const res = await secureFetch(url, {}, { ca: cert });
    assert.equal(res.status, 200);
    assert.deepEqual(await res.json(), { ok: true });
  });

  test("rejects a TLS 1.2-only server", async () => {
    const url = await startHttps({ maxVersion: "TLSv1.2" });
    await assert.rejects(secureFetch(url, {}, { ca: cert }));
  });

  test("rejects a TLS_AES_128_GCM_SHA256-only TLS 1.3 server", async () => {
    const url = await startHttps({
      minVersion: "TLSv1.3",
      maxVersion: "TLSv1.3",
      ecdhCurve: "X25519MLKEM768",
      ciphers: "TLS_AES_128_GCM_SHA256",
    });
    await assert.rejects(secureFetch(url, {}, { ca: cert }));
  });

  for (const curve of ["X25519", "P-256", "P-384"]) {
    test(`rejects a classical-only ${curve} server`, async () => {
      const url = await startHttps({ minVersion: "TLSv1.3", ecdhCurve: curve });
      await assert.rejects(secureFetch(url, {}, { ca: cert }));
    });
  }

  test("rejects an untrusted self-signed certificate", async () => {
    const url = await startHttps({});
    await assert.rejects(secureFetch(url), /self[- ]signed|certificate/i);
  });

  test("does not follow redirects, so the API key never reaches another origin", async () => {
    let leaked = false;
    const otherPort = await listen(
      http.createServer((_req, res) => {
        leaked = true;
        res.end();
      }),
    );
    const url = await startHttps({}, (_req, res) => {
      res.writeHead(307, { location: `http://127.0.0.1:${otherPort}/steal` });
      res.end();
    });
    const res = await secureFetch(
      url,
      { method: "POST", headers: { Authorization: "Bearer sk-test" }, body: "{}" },
      { ca: cert },
    );
    assert.equal(res.status, 307);
    assert.equal(res.ok, false);
    assert.equal(leaked, false);
  });

  test("enforces request timeout on a stalled upstream", async () => {
    let pendingRes;
    const port = await listen(
      http.createServer((_req, res) => {
        pendingRes = res;
        // Intentionally never ends response.
      }),
    );
    try {
      await assert.rejects(
        secureFetch(`http://127.0.0.1:${port}/slow`, { timeoutMs: 80 }),
        /timed out/i,
      );
    } finally {
      pendingRes?.destroy();
    }
  });

  test("enforces response body size cap", async () => {
    const port = await listen(
      http.createServer((_req, res) => {
        res.writeHead(200, { "content-type": "text/plain" });
        res.end("x".repeat(4096));
      }),
    );
    await assert.rejects(
      secureFetch(`http://127.0.0.1:${port}/big`, { maxBytes: 1024 }),
      /exceeded limit/i,
    );
  });

  test("enforces response body size cap on chunked streaming responses", async () => {
    const port = await listen(
      http.createServer((_req, res) => {
        res.writeHead(200, { "content-type": "text/plain", "transfer-encoding": "chunked" });
        res.write("a".repeat(600));
        res.write("b".repeat(600));
        res.end();
      }),
    );
    await assert.rejects(
      secureFetch(`http://127.0.0.1:${port}/stream`, { maxBytes: 1000 }),
      /exceeded limit/i,
    );
  });
});

describe("URL policy (OLLAMA_URL)", () => {
  test("accepts https and loopback http only", () => {
    for (const ok of [
      "http://localhost:11434",
      "http://127.0.0.1:11434",
      "http://[::1]:11434",
      "https://ollama.example.com",
      "https://api.voyageai.com/v1/embeddings",
    ]) {
      assert.equal(isAllowedUrl(ok), true, ok);
    }
    for (const bad of [
      "http://ollama.example.com:11434",
      "http://10.0.0.5:11434",
      "http://127.0.0.1.evil.com",
      "http://localhost.evil.com",
      "ftp://api.openai.com",
      "not a url",
    ]) {
      assert.equal(isAllowedUrl(bad), false, bad);
    }
    assert.throws(() => assertAllowedUrl("http://10.0.0.5:11434", "OLLAMA_URL"), /OLLAMA_URL must use https/);
  });

  test("secureFetch refuses non-loopback http before connecting", async () => {
    await assert.rejects(secureFetch("http://example.com/api/embeddings"), /must use https/);
  });

  test("secureFetch talks to a plain-http loopback server (default Ollama)", async () => {
    const port = await listen(
      http.createServer((req, res) => {
        let body = "";
        req.on("data", (c) => (body += c));
        req.on("end", () => {
          res.writeHead(200, { "content-type": "application/json" });
          res.end(JSON.stringify({ method: req.method, body: JSON.parse(body) }));
        });
      }),
    );
    const res = await secureFetch(`http://127.0.0.1:${port}/api/embeddings`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt: "x" }),
    });
    assert.equal(res.status, 200);
    assert.deepEqual(await res.json(), { method: "POST", body: { prompt: "x" } });
  });
});

describe("Node version policy & server startup", () => {
  test("validates Node >=24.7.0 minimum version check", () => {
    assert.equal(isSupportedNodeVersion("24.7.0"), true);
    assert.equal(isSupportedNodeVersion("24.7.1"), true);
    assert.equal(isSupportedNodeVersion("24.19.0"), true);
    assert.equal(isSupportedNodeVersion("25.0.0"), true);
    assert.equal(isSupportedNodeVersion("26.13.1"), true);
    assert.equal(isSupportedNodeVersion("24.6.9"), false);
    assert.equal(isSupportedNodeVersion("22.14.0"), false);
    assert.equal(isSupportedNodeVersion("20.18.0"), false);
    assert.throws(() => assertMinNodeVersion("24.6.0"), /Node\.js >=24\.7\.0/);
  });

  test("refuses a non-loopback http OLLAMA_URL when provider is ollama", () => {
    let out = "exited 0";
    try {
      execFileSync(process.execPath, ["dist/index.js"], {
        env: {
          ...process.env,
          THINKING_MCP_EMBEDDING_PROVIDER: "ollama",
          OLLAMA_URL: "http://10.0.0.5:11434",
          THINKING_MCP_DB_PATH: join(tmpdir(), "thinking-mcp-test-unused.db"),
        },
        stdio: ["ignore", "pipe", "pipe"],
        timeout: 10_000,
      });
    } catch (e) {
      out = String(e.stderr);
    }
    assert.match(out, /OLLAMA_URL must use https/);
  });
});
