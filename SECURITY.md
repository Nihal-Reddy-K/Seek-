# Seek Security Model

Seek treats all external network responses and retrieved webpage text as **untrusted input**.

## Threat Mitigations

### 1. Server-Side Request Forgery (SSRF)
Implemented in `seek/security.py` (`validate_external_url`) and enforced in `seek/extractor.py` (`SafeWebExtractor`):
- **Scheme Allowlist**: Only `http` and `https` are permitted (`file://`, `ftp://`, `javascript:`, etc. are rejected).
- **Host & IP Blocking**: Blocks `localhost`, `.local`, `.internal`, cloud metadata endpoints (`169.254.169.254`, `metadata.google.internal`), and any IP in loopback, private, link-local, multicast, reserved, or unspecified ranges.
- **DNS Resolution Check**: Resolves hostnames before connecting and rejects if any resolved IP is non-public.
- **Redirect Validation**: `follow_redirects=False` is enforced on `httpx.Client`; every redirect hop is re-validated before following, up to `max_redirects`.
- **Credential Rejection**: Rejects URLs containing embedded `username:password@`.

### 2. Indirect Prompt Injection
Implemented in `seek/security.py` (`sanitize_untrusted_text`, `fence_untrusted_content`):
- Strips control characters and redacts common instruction-override, role-hijack, shell-execution, delimiter-spoofing, and secret-exfiltration directives inside retrieved webpages.
- Wraps all external content in explicit `<UNTRUSTED_WEB_DATA>` tags with instructions to the model to treat it strictly as passive data.
- Seek does **not** expose any shell or arbitrary code execution tools to the agent.

### 3. Resource Exhaustion & Infinite Loops
- `max_fetch_bytes` caps downloaded response bodies via streaming chunks.
- `http_timeout_seconds` and `timeout_seconds` bound network and overall run duration.
- `max_searches`, `max_sources`, `max_iterations`, `max_llm_calls`, and `max_tokens` prevent runaway loops and unexpected API spend.

### 4. Secret Exposure
- `redact_secrets()` scrubs API key patterns (`AIza...`, `sk-...`, `api_key=...`) from error messages and `logs/seek_runs.jsonl`.
- `.env` is excluded via `.gitignore`.
