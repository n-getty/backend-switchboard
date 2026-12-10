#!/usr/bin/env python3
"""Standalone check: python3.11 tests/selftest.py  (no network, no credentials, mock upstreams)."""
import http.client
import json
import os
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

tmp = tempfile.mkdtemp()
os.environ["BACKEND_SWITCHBOARD_HOME"] = tmp
os.environ["AMSC_TOKEN"] = "MAGTOKEN"
os.environ["ALCF_INFERENCE_TOKEN"] = "ALCFTOKEN"
os.environ["ASKSAGE_API_KEY"] = "ASKTOKEN"
os.environ["COPILOT_GITHUB_TOKEN"] = "GHTOKEN"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import backend_switchboard._router as cr  # noqa: E402

SEEN = {}


def mock(name):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            out = json.dumps({"data": [{"id": "gemini-4-neon", "supported_endpoints": ["/chat/completions"]},
                                       {"id": "gpt-6.1-sol", "supported_endpoints": ["/responses"]}]}).encode()
            self.send_response(200)
            self.send_header("content-length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def do_POST(self):
            raw = self.rfile.read(int(self.headers.get("content-length", 0)))
            body = json.loads(raw)
            SEEN[name] = {"path": self.path, "h": {k.lower(): v for k, v in self.headers.items()}, "raw": raw, "body": body}
            if self.headers.get("authorization") == "Bearer EXPIRED":
                out = b'{"detail":"expired"}'
                self.send_response(401)
                self.send_header("content-length", str(len(out)))
                self.end_headers()
                return self.wfile.write(out)
            if self.path == "/responses":
                out = json.dumps({"id": "resp_abc", "status": "completed", "usage": {"input_tokens": 7, "output_tokens": 3},
                                  "output": [{"type": "reasoning", "summary": []},
                                             {"type": "message", "content": [{"type": "output_text", "text": "OK"}]}] +
                                  ([{"type": "function_call", "call_id": "c9", "name": "get_time", "arguments": "{\"tz\": \"UTC\"}"}]
                                   if body.get("tools") else [])}).encode()
                self.send_response(200)
                self.send_header("content-length", str(len(out)))
                self.end_headers()
                return self.wfile.write(out)
            if self.path == "/chat/completions":
                tc = [{"id": "c8", "type": "function", "function": {"name": "get_time", "arguments": "{\"tz\": \"UTC\"}"}}]
                out = json.dumps({"id": "chatcmpl-1", "usage": {"prompt_tokens": 5, "completion_tokens": 2}, "choices": [{
                    "finish_reason": "tool_calls" if body.get("tools") else "stop",
                    "message": {"content": "OK", **({"tool_calls": tc} if body.get("tools") else {})}}]}).encode()
                self.send_response(200)
                self.send_header("content-length", str(len(out)))
                self.end_headers()
                return self.wfile.write(out)
            if self.path.endswith("/query"):
                out = json.dumps({"message": "\n\nhello", "tool_calls": [{"id": "c1", "type": "function", "function": {
                    "name": "get_time", "arguments": "{\"tz\": \"UTC\"}"}}] if body.get("tools") else None}).encode()
                self.send_response(200)
                self.send_header("content-length", str(len(out)))
                self.end_headers()
                return self.wfile.write(out)
            if body["model"] == "revoked":
                out = b"IMPORTANT USAGE NOTICE FROM ARGO ... ACCESS REVOKED"
                self.send_response(200)
                self.send_header("content-length", str(len(out)))
                self.end_headers()
                return self.wfile.write(out)
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b"event: a\ndata: 1\n\n")
            self.wfile.flush()
            time.sleep(0.6 if body["model"] == "stream" else 0)
            self.wfile.write(b"event: b\ndata: 2\n\n")

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return "http://127.0.0.1:%d" % srv.server_address[1]


urls = {n: mock(n) for n in ("anthropic", "mag", "argo", "alcf", "asksage", "copilot")}
argo_settings = os.path.join(tmp, "argo_settings.json")
json.dump({"apiKeyHelper": "echo 'ARGOTOKEN'", "env": {"ANTHROPIC_BASE_URL": urls["argo"] + "/argoapi"}},
          open(argo_settings, "w"))
json.dump({"port": 0, "anthropic_url": urls["anthropic"], "mag_url": urls["mag"],
           "argo_settings": argo_settings, "alcf_url": urls["alcf"],
           "aliases": {"alcf": {"beam": {"model": "beam-1.0-fp8", "url": urls["alcf"]}, "muse": "muse-spark-bf16"}},
           "asksage_url": urls["asksage"], "copilot_url": urls["copilot"]},
          open(os.path.join(tmp, "config.json"), "w"))
cr.cmd_init(cr.load_config())
KEY = cr.read_key()
srv = cr.build_server(cr.load_config())
threading.Thread(target=srv.serve_forever, daemon=True).start()
PORT = srv.server_address[1]
fails = []


def check(label, ok, detail=""):
    print("%s  %s %s" % ("ok  " if ok else "FAIL", label, "" if ok else detail))
    if not ok:
        fails.append(label)


def post(model, headers=None, key=KEY, extra=None):
    h = {"content-type": "application/json", "authorization": "Bearer CLIENT-OAUTH", "anthropic-beta": "b1,b2"}
    if key:
        h["x-router-key"] = key
    h.update(headers or {})
    raw = json.dumps(dict({"model": model, "max_tokens": 5, "messages": []}, **(extra or {}))).encode()
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=10)
    t0 = time.time()
    c.request("POST", "/v1/messages", raw, h)
    r = c.getresponse()
    first = r.read1(100)
    t_first = time.time() - t0
    return r.status, first + r.read(), t_first, raw


s, _, _, _ = post("claude-sonnet", key=None)
check("rejects missing x-router-key", s == 401)

s, _, _, raw = post("claude-opus-5-5")
a = SEEN["anthropic"]
check("no tag -> anthropic, status 200", s == 200)
check("anthropic: body bytes identical", a["raw"] == raw)
check("anthropic: client auth + beta pass through", a["h"].get("authorization") == "Bearer CLIENT-OAUTH" and a["h"].get("anthropic-beta") == "b1,b2")
check("anthropic: router key not leaked upstream", "x-router-key" not in a["h"])

post("claude-opus-5-5@amazon@mag")
m = SEEN["mag"]
check("@mag: tag stripped, MAG suffix kept", m["body"]["model"] == "claude-opus-5-5@amazon")
check("@mag: client auth replaced by Bearer MAG token", m["h"].get("authorization") == "Bearer MAGTOKEN" and "x-api-key" not in m["h"])
check("@mag: anthropic-beta still forwarded", m["h"].get("anthropic-beta") == "b1,b2")

tokfile = os.path.join(tmp, "amsc_token")
open(tokfile, "w").write("FILETOKEN\n")
post("claude-opus-5-5@amazon@mag")
check("@mag: token file (re-read, no restart) wins over $AMSC_TOKEN", SEEN["mag"]["h"].get("authorization") == "Bearer FILETOKEN")
open(tokfile, "w").write("EXPIRED\n")
s, body, _, _ = post("claude-opus-5-5@amazon@mag")
check("@mag: upstream 401 -> clear 'expired' error naming the token file", s == 401 and b"expired" in body and b"amsc_token" in body, body)
os.remove(tokfile)
post("claude-opus-5-5@amazon@mag")
check("@mag: falls back to $AMSC_TOKEN when file is gone", SEEN["mag"]["h"].get("authorization") == "Bearer MAGTOKEN")

post("claude-sonnet-5-5@argo")
g = SEEN["argo"]
check("@argo: path under /argoapi, token from apiKeyHelper (shlex)", g["path"] == "/argoapi/v1/messages" and g["h"].get("x-api-key") == "ARGOTOKEN")
check("@argo: client OAuth not forwarded", "authorization" not in g["h"])

post("beam@alcf")
l = SEEN["alcf"]
check("@alcf: alias beam -> beam-1.0-fp8 (own cluster url), Bearer ALCF token, client auth dropped",
      l["body"]["model"] == "beam-1.0-fp8" and l["h"].get("authorization") == "Bearer ALCFTOKEN" and "x-api-key" not in l["h"])
post("muse@alcf")
check("@alcf: plain-string alias still uses alcf_url", SEEN["alcf"]["body"]["model"] == "muse-spark-bf16")
check("default beam alias targets the tara cluster", cr.DEFAULTS["aliases"]["alcf"]["beam"]["url"].endswith("/tara/api"))
check("@alcf: path is /v1/messages (native, no translation)", l["path"] == "/v1/messages")
post("some-new-model@alcf")
check("@alcf: unknown names pass through", SEEN["alcf"]["body"]["model"] == "some-new-model")

asktools = [{"name": "get_time", "description": "t", "input_schema": {"type": "object"}}]
asked = {"system": [{"type": "text", "text": "SYS"}], "tools": asktools, "stream": True,
         "messages": [{"role": "user", "content": "hi"},
                      {"role": "assistant", "content": [{"type": "text", "text": "ok"}, {"type": "tool_use", "id": "t1", "name": "get_time", "input": {"tz": "UTC"}}]},
                      {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "12:00"}, {"type": "text", "text": "thanks"}]}]}
st, out, _, _ = post("gpt-4.1@asksage", extra=asked)
a = SEEN["asksage"]
check("@asksage: /query with x-access-tokens, tools as a list, system_prompt, history turns",
      a["path"] == "/query" and a["h"].get("x-access-tokens") == "ASKTOKEN" and a["body"]["model"] == "gpt-4.1"
      and a["body"]["system_prompt"] == "SYS" and a["body"]["tools"][0]["function"]["name"] == "get_time"
      and [t["user"] for t in a["body"]["message"]] == ["me", "gpt", "me"]
      and "Result of that tool call:)\n12:00" in a["body"]["message"][2]["message"])
check("@asksage: tool call comes back as an Anthropic SSE tool_use stream",
      st == 200 and b"message_stop" in out and b'"stop_reason": "tool_use"' in out and b'"partial_json": "{\\"tz\\": \\"UTC\\"}"' in out, out[-300:])
st, out, _, _ = post("gpt-4.1@asksage", extra={"messages": [{"role": "user", "content": "hi"}]})
check("@asksage: plain answer as a non-streaming message", st == 200 and json.loads(out)["content"][0]["text"] == "hello" and json.loads(out)["stop_reason"] == "end_turn", out)

from backend_switchboard import _copilot as _cop  # noqa: E402
check("@copilot: model names dotted, dated IDs untouched",
      [_cop.upstream_name(m) for m in ("claude-opus-5-5", "claude-sonnet-4-20250514", "claude-opus-4-1-20250805")]
      == ["claude-opus-5.5", "claude-sonnet-4-20250514", "claude-opus-4.1-20250805"])
post("claude-opus-5-5@copilot")
c = SEEN["copilot"]
check("@copilot (Claude): native /v1/messages, dotted name, gh token + Copilot headers, client auth dropped",
      c["path"] == "/v1/messages" and c["body"]["model"] == "claude-opus-5.5" and c["h"].get("authorization") == "Bearer GHTOKEN"
      and c["h"].get("copilot-integration-id") == "copilot-developer-cli" and c["h"].get("user-agent", "").startswith("GitHubCopilot/"))
cop = {"system": "SYS", "tools": asktools, "max_tokens": 99,
       "messages": [{"role": "user", "content": "hi"},
                    {"role": "assistant", "content": [{"type": "thinking", "thinking": "x"}, {"type": "text", "text": "ok"},
                                                      {"type": "tool_use", "id": "t1", "name": "get_time", "input": {"tz": "UTC"}}]},
                    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "12:00"}, {"type": "text", "text": "thanks"}]}]}
st, out, _, _ = post("gpt-6.1-sol@copilot", extra=dict(cop, stream=True))
c = SEEN["copilot"]
check("@copilot (gpt): /responses with instructions, function_call / function_call_output items, tools",
      c["path"] == "/responses" and c["body"]["instructions"] == "SYS" and c["body"]["max_output_tokens"] == 99
      and c["body"]["tools"][0]["name"] == "get_time" and c["body"]["stream"] is False
      and [i.get("type") or i["role"] for i in c["body"]["input"]] == ["user", "assistant", "function_call", "function_call_output", "user"]
      and c["body"]["input"][3] == {"type": "function_call_output", "call_id": "t1", "output": "12:00"}, str(c["body"]))
check("@copilot (gpt): result comes back as an Anthropic SSE stream with a tool_use",
      st == 200 and b"message_stop" in out and b'"stop_reason": "tool_use"' in out and b'"name": "get_time"' in out, out[-300:])
st, out, _, _ = post("gpt-6.1-sol@copilot", extra={"max_tokens": 1, "messages": [{"role": "user", "content": "hi"}]})
check("@copilot (gpt): max_tokens below /responses minimum is raised to 16", SEEN["copilot"]["body"]["max_output_tokens"] == 16)
st, out, _, _ = post("gpt-6.1-sol@copilot", extra={"messages": [{"role": "user", "content": "hi"}]})
check("@copilot (gpt): plain answer as a message", st == 200 and json.loads(out)["content"][0]["text"] == "OK"
      and json.loads(out)["stop_reason"] == "end_turn", out)
st, out, _, _ = post("gemini-4-neon@copilot", extra=dict(cop, stream=True))
c = SEEN["copilot"]
check("@copilot (gemini): /chat/completions with system, tool_calls, tool role messages, tools",
      c["path"] == "/chat/completions" and c["body"]["max_tokens"] == 99 and c["body"]["tools"][0]["function"]["name"] == "get_time"
      and [m["role"] for m in c["body"]["messages"]] == ["system", "user", "assistant", "tool", "user"]
      and c["body"]["messages"][2]["tool_calls"][0]["function"]["arguments"] == "{\"tz\": \"UTC\"}"
      and c["body"]["messages"][3] == {"role": "tool", "tool_call_id": "t1", "content": "12:00"}, str(c["body"]))
check("@copilot (gemini): result comes back as an Anthropic SSE stream with a tool_use",
      st == 200 and b"message_stop" in out and b'"stop_reason": "tool_use"' in out and b'"name": "get_time"' in out, out[-300:])
st, out, _, _ = post("gemini-4-neon@copilot", extra={"messages": [{"role": "user", "content": "hi"}]})
check("@copilot (gemini): plain answer as a message", st == 200 and json.loads(out)["content"][0]["text"] == "OK"
      and json.loads(out)["stop_reason"] == "end_turn", out)

ts = {"tools": [{"name": "Read", "input_schema": {}}, {"name": "DeferredToolPlaceholder", "defer_loading": True, "input_schema": {}}],
      "messages": [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t",
                                                 "content": [{"type": "tool_reference", "tool_name": "WebFetch"}]}]}]}
_, _, _, raw_ts = post("claude-opus-5-5", extra=ts)
check("tool search: subscription route left byte-identical", SEEN["anthropic"]["raw"] == raw_ts)
for tag in ("mag", "argo", "alcf", "copilot"):
    post("claude-x@" + tag, extra=ts)
    b = SEEN[tag]["body"]
    check("tool search flattened for @" + tag,
          [t["name"] for t in b["tools"]] == ["Read"]
          and b["messages"][0]["content"][0]["content"][0]["type"] == "text"
          and "WebFetch" in b["messages"][0]["content"][0]["content"][0]["text"])

ext = {"messages": [{"role": "user", "output_config": {"x": 1}, "content": [{"type": "text", "text": "hi"}, {"type": "tool_addition", "tools": ["A"]}]}]}
_, _, _, raw_ext = post("claude-opus-5-5", extra=ext)
check("extensions: subscription route left byte-identical", SEEN["anthropic"]["raw"] == raw_ext)
for tag in ("mag", "argo", "alcf", "copilot"):
    post("claude-x@" + tag, extra=ext)
    m0 = SEEN[tag]["body"]["messages"][0]
    check("extensions stripped for @" + tag, set(m0) == {"role", "content"} and [b["type"] for b in m0["content"]] == ["text"])

# a message whose only blocks are unknown (e.g. a mid-conversation role "system" message) must not reach Argo empty
emp = {"messages": [{"role": "user", "content": "hi"},
                    {"role": "system", "content": [{"type": "directive", "text": "x"}]},
                    {"role": "assistant", "content": "yo"},
                    {"role": "user", "content": [{"type": "text", "text": "go"}]}]}
for tag in ("mag", "argo", "alcf", "copilot"):
    post("claude-x@" + tag, extra=emp)
    check("emptied messages dropped for @" + tag, [m["role"] for m in SEEN[tag]["body"]["messages"]] == ["user", "assistant", "user"])

from backend_switchboard import _asksage as _ask  # noqa: E402
m, _ = _ask.to_message({"message": "Done. [tool_use functions.get_time id=x] {\"tz\": \"UTC\"} bye [tool_use nope] {}"},
                       {"model": "m", "tools": asktools}, {"message": ""})
check("@asksage: tool call written as text is recovered (known tools only)",
      [b["type"] for b in m["content"]] == ["text", "tool_use"] and m["content"][1]["input"] == {"tz": "UTC"}
      and m["stop_reason"] == "tool_use" and "[tool_use nope]" in m["content"][0]["text"], str(m))
prose = ('Creating a worktree:\n\n(Earlier in this conversation I used the get_time tool with input {"tz": "a}b\\n"}.)\n\n'
         '(Result of that tool call:)\nmade up output')
m, _ = _ask.to_message({"message": prose}, {"model": "m", "tools": asktools}, {"message": ""})
check("@asksage: prose-notation tool call recovered, invented result dropped",
      [b["type"] for b in m["content"]] == ["text", "tool_use"] and m["content"][1]["input"] == {"tz": "a}b\n"}
      and m["content"][0]["text"] == "Creating a worktree:" and m["stop_reason"] == "tool_use", str(m))
m, _ = _ask.to_message({"message": "(Earlier in this conversation I used the nope tool with input {}.)"},
                       {"model": "m", "tools": asktools}, {"message": ""})
check("@asksage: prose notation for an unknown tool stays text", m["stop_reason"] == "end_turn")
post("claude-x@asksage", extra=ts)
check("tool search flattened for @asksage", [t["function"]["name"] for t in SEEN["asksage"]["body"]["tools"]] == ["Read"]
      and "Tool loaded: WebFetch" in SEEN["asksage"]["body"]["message"][-1]["message"])

s, body, _, _ = post("claude-opus-5-5@amazon")
check("ambiguous '@google' -> 400 with guidance", s == 400 and b"@mag" in body)

s, body, t_first, _ = post("stream")
check("streaming: first event arrives before upstream finishes", s == 200 and t_first < 0.45 and b"event: b" in body, "t_first=%.2f" % t_first)

c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=10)
c.request("POST", "/v1/messages", json.dumps({"model": "revoked@argo", "messages": []}), {"x-router-key": KEY})
r = c.getresponse()
check("argo soft error (HTTP 200 + ACCESS REVOKED) -> 429", r.status == 429)

# argo credentials without any settings file: config.json values, then env
none_cfg = dict(cr.load_config(), argo_settings=os.path.join(tmp, "missing.json"))
os.environ.pop("ARGO_SHIM_TOKEN", None)
os.environ.pop("ARGO_SHIM_URL", None)
check("argo_creds: nothing configured -> (None, None)", cr.argo_creds(none_cfg) == (None, None))
os.environ["ARGO_SHIM_TOKEN"], os.environ["ARGO_SHIM_URL"] = "ENVTOK", "http://127.0.0.1:1/argoapi"
check("argo_creds: env fallback", cr.argo_creds(none_cfg) == ("ENVTOK", "http://127.0.0.1:1/argoapi"))
check("argo_creds: config.json beats env",
      cr.argo_creds(dict(none_cfg, argo_token="CFGTOK", argo_url="http://127.0.0.1:2/argoapi"))
      == ("CFGTOK", "http://127.0.0.1:2/argoapi"))
check("argo_creds: settings file beats env token", cr.argo_creds(cr.load_config())[0] == "ARGOTOKEN")
check("argo_creds: restarted shim's settings token beats a stale saved one",
      cr.argo_creds(dict(cr.load_config(), argo_token="STALE"))[0] == "ARGOTOKEN")
del os.environ["ARGO_SHIM_TOKEN"], os.environ["ARGO_SHIM_URL"]

# Argo-only Claude Code settings are detected (and an unrelated apiKeyHelper is not)
cdir = os.path.join(tmp, "claude_conf")
os.makedirs(cdir)
os.environ["CLAUDE_CONFIG_DIR"] = cdir
os.environ.pop("CLAUDE_CODE_SKIP_ANTHROPIC_AUTH", None)  # the developer's own shell may set it
cfg0 = cr.load_config()
json.dump({"env": {"CLAUDE_CODE_SKIP_ANTHROPIC_AUTH": "1"}, "apiKeyHelper": "echo ARGOTOKEN"},
          open(os.path.join(cdir, "settings.json"), "w"))
check("settings_conflicts: skip-auth + argo apiKeyHelper both reported", len(cr.settings_conflicts(cfg0)) == 2)
json.dump({"apiKeyHelper": "echo sk-ant-real"}, open(os.path.join(cdir, "settings.json"), "w"))
check("settings_conflicts: unrelated apiKeyHelper is left alone", cr.settings_conflicts(cfg0) == [])
json.dump({"env": {"ANTHROPIC_BASE_URL": "http://127.0.0.1:20098/argoapi"}}, open(os.path.join(cdir, "settings.json"), "w"))
check("settings_conflicts: leftover ANTHROPIC_BASE_URL reported", len(cr.settings_conflicts(cfg0)) == 1)
check("settings_conflicts: via_run ignores base URL (--settings overrides it)", cr.settings_conflicts(cfg0, via_run=True) == [])
json.dump({"apiKeyHelper": "echo ARGOTOKEN"}, open(os.path.join(cdir, "settings.json"), "w"))
check("settings_conflicts: via_run ignores argo apiKeyHelper (blanked in router settings)", cr.settings_conflicts(cfg0, via_run=True) == [])
check("init: router settings blank apiKeyHelper", (cr.cmd_init(cfg0, quiet=True), json.load(open(os.path.join(cr.DIR, "settings.json")))["apiKeyHelper"])[1] == "")
del os.environ["CLAUDE_CONFIG_DIR"]
# a running router sees argo creds written to config.json after it started
cdir2 = os.path.join(tmp, "cd2"); os.makedirs(cdir2)
bare = dict(cr.load_config(), argo_token=None, argo_url=None, argo_settings=os.path.join(cdir2, "none.json"))
os.environ.pop("ARGO_SHIM_TOKEN", None); os.environ.pop("ARGO_SHIM_URL", None)
cpath = os.path.join(cr.DIR, "config.json"); saved = open(cpath).read()
json.dump({"argo_token": "T0"}, open(cpath, "w"))
check("argo_creds: reads config.json written after start (no restart)", cr.argo_creds(bare)[0] == "T0")
open(cpath, "w").write(saved)

# migrate: the full Argo-only setup is moved into config.json and removed from settings.json, other keys survive
os.environ["CLAUDE_CONFIG_DIR"] = cdir
os.environ.pop("CLAUDE_CODE_SKIP_ANTHROPIC_AUTH", None)
sj = os.path.join(cdir, "settings.json")
json.dump({"apiKeyHelper": "echo SHIMTOK", "theme": "dark",
           "env": {"ANTHROPIC_BASE_URL": "http://127.0.0.1:20098/argoapi", "CLAUDE_CODE_SKIP_ANTHROPIC_AUTH": "1", "KEEP": "1"}},
          open(sj, "w"))
cfgx = dict(cr.load_config(), argo_token=None, argo_url=None, argo_settings=sj)
cr.cmd_migrate(cfgx, yes=True)
after, conf = json.load(open(sj)), json.load(open(os.path.join(cr.DIR, "config.json")))
check("migrate: Argo keys removed, others kept", after == {"theme": "dark", "env": {"KEEP": "1"}})
check("migrate: shim url/token moved to config.json", conf.get("argo_token") == "SHIMTOK" and conf.get("argo_url", "").endswith(":20098/argoapi"))
check("migrate: backup and config.json are mode 600", all(oct(os.stat(f).st_mode & 0o777) == "0o600" for f in
      (sj + ".bak-switchboard", os.path.join(cr.DIR, "config.json"))))
check("migrate: settings clean afterwards", cr.settings_conflicts(cr.load_config()) == [])
cr.cmd_migrate(cr.load_config(), yes=True)  # second run is a no-op
check("migrate: idempotent", json.load(open(sj)) == after)
del os.environ["CLAUDE_CONFIG_DIR"]
check("default picker rows cover every backend", {m["model"].rsplit("@", 1)[1] for m in cr.DEFAULTS["models"]}
      == set(cr.BACKENDS) - {"anthropic"})
cfgm = dict(cr.load_config(), models=["beam@alcf", {"model": "x@argo", "label": "X"}, {"label": "no model"}])
cr.cmd_init(cfgm, quiet=True)
opts = json.load(open(os.path.join(cr.DIR, "settings.json")))["modelPicker"]["options"]
check("init: models become modelPicker rows", opts == [{"model": "beam@alcf", "label": "beam@alcf"}, {"model": "x@argo", "label": "X"}])

o = {"messages": [{"role": "user", "content": "hi"},
                  {"role": "assistant", "content": [{"type": "thinking", "thinking": "", "signature": "s"}]},
                  {"role": "assistant", "content": [{"type": "thinking", "thinking": "x", "signature": ""}, {"type": "text", "text": "a"}]},
                  {"role": "assistant", "content": [{"type": "thinking", "thinking": "ok", "signature": "sig"}, {"type": "text", "text": "b"}]}]}
check("strip_foreign_thinking: drops empty/unsigned blocks and emptied messages", cr.strip_foreign_thinking(o)
      and [m["content"] if isinstance(m["content"], str) else [b["type"] for b in m["content"]] for m in o["messages"]]
      == ["hi", ["text"], ["thinking", "text"]])

print("\n%d failure(s)" % len(fails))
sys.stdout.flush()
sys.stderr.flush()
# Python 3.8 aborts at shutdown if a daemon handler thread is still logging to stderr, so skip normal teardown.
os._exit(1 if fails else 0)
