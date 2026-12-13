# Security Policy

## Transport Security (Post-Quantum TLS Policy)

Every outbound network call made by `thinking-mcp` (Voyage AI, OpenAI, Anthropic, and Ollama) goes through `secureFetch` in `src/tls.ts`, which enforces:

- **Protocol version:** TLS 1.3 only (`minVersion: "TLSv1.3"`, `maxVersion: "TLSv1.3"`). TLS 1.2 and earlier are rejected.
- **Post-quantum key exchange:** Hybrid `X25519MLKEM768` only (`ecdhCurve: "X25519MLKEM768"`), with no classical fallback (`X25519`, `P-256`, or `P-384` only servers are rejected). Requires Node.js `>=24.7.0` (OpenSSL 3.5+), enforced at startup.
- **Symmetric cipher floor:** 256-bit AEAD suites only (`TLS_AES_256_GCM_SHA384:TLS_CHACHA20_POLY1305_SHA256`). 128-bit suites such as `TLS_AES_128_GCM_SHA256` are rejected.
- **Certificate verification:** Strict `rejectUnauthorized: true` on all HTTPS requests.
- **Loopback-only plaintext HTTP:** `http://` is permitted exclusively for loopback hosts (`localhost`, `127.0.0.1`, `[::1]`) to support local Ollama. Remote endpoints must use `https://`.
- **No redirect following:** 3xx responses are returned without following `Location`, preventing API keys from leaking to another origin.
- **Resource bounds:** Requests enforce a default 30-second timeout and a 10 MiB response body cap.

Upstream certificate authentication (server leaf certificates served by third-party APIs) remains controlled by those providers until they adopt post-quantum signature algorithms such as ML-DSA.

## Local Storage Model

`thinking-mcp` communicates exclusively over local stdio (`StdioServerTransport`) and does not open any listening network socket. All graph data, embeddings, framing directives, and traces are stored in a local SQLite database (`~/.thinking-mcp/mind.db` by default, configurable via `THINKING_MCP_DB_PATH`).

- Parent directories are created with mode `0700`.
- Database writes use an atomic temporary file created and `chmod`-enforced to mode `0600` before rename.
- All database reads and writes with variable input use parameterized SQL statements (`db.prepare` + `bind` or `db.run` with bound parameters).
- API keys are read from environment variables and never written to SQLite or logged to stderr.

## Reporting a Vulnerability

If you discover a security vulnerability in `thinking-mcp`, please do not disclose it in a public issue before maintainers can investigate. Report it privately using GitHub Security Advisories on `multimail-dev/thinking-mcp` (Security tab -> Report a vulnerability), or contact the maintainers via `security@multimail.dev`.

Include a clear description of the issue, reproduction steps or a minimal proof of concept, and the version or commit SHA affected.
