"""@copilot: GitHub Copilot's API (https://api.githubcopilot.com), authenticated with your `gh` login.

Copilot lists the endpoints each model supports. Claude models serve the Anthropic Messages API natively and are
forwarded by the router like any other native backend. Models that only offer OpenAI's /responses API (gpt-*, grok-*,
mai-*) are translated here, in process (stdlib only), as are models that only offer /chat/completions (gemini-*).
Answers are requested whole and streaming is emulated.
"""
import http.client
import json
import os
import re
import shutil
import ssl
import subprocess
import threading
import time
from urllib.parse import urlsplit

from ._asksage import _text, _tokens, sse

HEADERS = {"user-agent": "GitHubCopilot/1.0.105", "copilot-integration-id": "copilot-developer-cli",
           "x-initiator": "user"}
_tok = {"lock": threading.Lock(), "token": None, "at": 0.0}
_models = {"lock": threading.Lock(), "map": None, "at": 0.0}


def token():
    """COPILOT_GITHUB_TOKEN / GH_TOKEN / GITHUB_TOKEN if set, else `gh auth token` (cached 2 min)."""
    for var in ("COPILOT_GITHUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"):
        if os.environ.get(var):
            return os.environ[var]
    with _tok["lock"]:
        if _tok["token"] and time.time() - _tok["at"] < 120:
            return _tok["token"]
        exe = shutil.which("gh") or os.path.join(os.path.expanduser("~"), ".local/bin/gh")
        try:
            out = subprocess.run([exe, "auth", "token"], capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired):
            return None
        _tok["token"], _tok["at"] = out.stdout.strip() or None, time.time()
        return _tok["token"]


def upstream_name(model):
    """Claude Code says claude-opus-5-5; Copilot says claude-opus-5.5."""
    if model.startswith("claude-"):
        return re.sub(r"-(\d{1,2})-(\d{1,2})(?=-|$)", r"-\1.\2", model)
    return model


def _conn(cfg, timeout):
    u = urlsplit(cfg["copilot_url"])
    if u.scheme == "https":
        return u, http.client.HTTPSConnection(u.hostname, u.port or 443, timeout=timeout, context=ssl.create_default_context())
    return u, http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)


def _get(cfg, path, tok):
    u, conn = _conn(cfg, 30)
    try:
        conn.request("GET", u.path.rstrip("/") + path, headers=dict(HEADERS, authorization="Bearer " + tok))
        r = conn.getresponse()
        return r.status, r.read()
    finally:
        conn.close()


def _fetch_models(cfg, tok):
    status, raw = _get(cfg, "/models", tok)
    if status != 200:
        raise ValueError("HTTP %s" % status)
    m = {}
    for d in json.loads(raw)["data"]:
        eps = d.get("supported_endpoints") or []
        m[d["id"]] = ("messages" if "/v1/messages" in eps else "responses" if "/responses" in eps
                      else "chat" if "/chat/completions" in eps else None)
    return m


def endpoint(cfg, model, tok):
    """'messages', 'responses' or 'chat' for this model, from Copilot's model list (cached 10 min; a failed fetch keeps
    the old list and is retried after 1 min). The fetch runs outside the lock so a slow /models can't stall requests."""
    with _models["lock"]:
        stale = _models["map"] is None or time.time() > _models["at"]
        if stale:
            _models["at"] = time.time() + 60  # claim the refresh; other requests use the old map meanwhile
    if stale:
        try:
            m = _fetch_models(cfg, tok)
            with _models["lock"]:
                _models["map"], _models["at"] = m, time.time() + 600
        except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException):
            pass
    hit = (_models["map"] or {}).get(model)
    return hit or ("messages" if model.startswith("claude-") else "responses")


def _image(b):
    s = b.get("source") or {}
    url = s.get("url") if s.get("type") == "url" else "data:%s;base64,%s" % (s.get("media_type"), s.get("data"))
    return {"type": "input_image", "image_url": url}


def to_responses(obj):
    """Anthropic request body -> OpenAI Responses payload."""
    system = obj.get("system")
    if isinstance(system, list):
        system = "\n\n".join(b.get("text", "") for b in system if isinstance(b, dict))
    items = []
    for m in obj.get("messages", []):
        content = m.get("content")
        asst = m.get("role") == "assistant"
        tt = "output_text" if asst else "input_text"
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        parts = []

        def flush():
            if parts:
                items.append({"role": "assistant" if asst else "user", "content": list(parts)})
                del parts[:]
        for b in content or []:
            t = b.get("type")
            if t == "text" and b.get("text"):
                parts.append({"type": tt, "text": b["text"]})
            elif t == "image" and not asst:
                parts.append(_image(b))
            elif t == "tool_use":
                flush()
                items.append({"type": "function_call", "call_id": b["id"], "name": b["name"],
                              "arguments": json.dumps(b.get("input", {}))})
            elif t == "tool_result":
                flush()
                out = _text(b.get("content"))
                items.append({"type": "function_call_output", "call_id": b["tool_use_id"],
                              "output": ("Error: " + out) if b.get("is_error") else out})
        flush()
    r = {"model": obj["model"], "input": items, "stream": False}
    if system:
        r["instructions"] = system
    if obj.get("max_tokens"):
        r["max_output_tokens"] = max(obj["max_tokens"], 16)  # /responses rejects <16; Claude Code's model probe sends 1
    tools = [{"type": "function", "name": t["name"], "description": t.get("description", ""),
              "parameters": t.get("input_schema", {"type": "object"})}
             for t in obj.get("tools") or [] if isinstance(t, dict) and t.get("name")]
    if tools:
        r["tools"] = tools
        tc = obj.get("tool_choice") or {}
        if tc.get("type") == "any":
            r["tool_choice"] = "required"
        elif tc.get("type") == "tool":
            r["tool_choice"] = {"type": "function", "name": tc.get("name")}
        elif tc.get("type") == "none":
            r["tool_choice"] = "none"
    return r


def to_message(d, req):
    """Responses result -> (Anthropic message dict, None) or (None, (status, type, message))."""
    if isinstance(d.get("error"), dict):
        e = d["error"]
        return None, (502, "api_error", e.get("message") or e.get("code") or "upstream error")
    content = []
    for it in d.get("output") or []:
        if it.get("type") == "message":
            text = "".join(c.get("text", "") for c in it.get("content") or [] if c.get("type") == "output_text")
            if text.strip():
                content.append({"type": "text", "text": text})
        elif it.get("type") == "function_call":
            try:
                args = json.loads(it.get("arguments") or "{}")
            except ValueError:
                args = {}
            content.append({"type": "tool_use", "id": it.get("call_id") or it.get("id"), "name": it.get("name"),
                            "input": args if isinstance(args, dict) else {}})
    tool = any(b["type"] == "tool_use" for b in content)
    cut = d.get("status") == "incomplete"
    refused = cut and (d.get("incomplete_details") or {}).get("reason") == "content_filter"
    u = d.get("usage") or {}
    return {"id": "msg_" + (d.get("id") or "x").replace("resp_", "")[:24], "type": "message", "role": "assistant",
            "model": req["model"], "content": content or [{"type": "text", "text": ""}],
            "stop_reason": "tool_use" if tool else "refusal" if refused else "max_tokens" if cut else "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": u.get("input_tokens") or _tokens(req.get("messages", [])),
                      "output_tokens": u.get("output_tokens") or _tokens(content)}}, None


def _chat_image(b):
    return {"type": "image_url", "image_url": {"url": _image(b)["image_url"]}}


def to_chat(obj):
    """Anthropic request body -> OpenAI Chat Completions payload."""
    system = obj.get("system")
    if isinstance(system, list):
        system = "\n\n".join(b.get("text", "") for b in system if isinstance(b, dict))
    msgs = [{"role": "system", "content": system}] if system else []
    for m in obj.get("messages", []):
        content = m.get("content")
        asst = m.get("role") == "assistant"
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        parts, calls = [], []

        def flush():
            if asst and (parts or calls):
                msg = {"role": "assistant", "content": "".join(p["text"] for p in parts) or None}
                if calls:
                    msg["tool_calls"] = list(calls)
                msgs.append(msg)
            elif parts:
                msgs.append({"role": "user", "content": list(parts)})
            del parts[:], calls[:]
        for b in content or []:
            t = b.get("type")
            if t == "text" and b.get("text"):
                parts.append({"type": "text", "text": b["text"]})
            elif t == "image" and not asst:
                parts.append(_chat_image(b))
            elif t == "tool_use":
                calls.append({"id": b["id"], "type": "function",
                              "function": {"name": b["name"], "arguments": json.dumps(b.get("input", {}))}})
            elif t == "tool_result":
                flush()
                out = _text(b.get("content"))
                msgs.append({"role": "tool", "tool_call_id": b["tool_use_id"],
                             "content": ("Error: " + out) if b.get("is_error") else out})
        flush()
    r = {"model": obj["model"], "messages": msgs, "stream": False}
    if obj.get("max_tokens"):
        r["max_tokens"] = obj["max_tokens"]
    tools = [{"type": "function", "function": {"name": t["name"], "description": t.get("description", ""),
                                               "parameters": t.get("input_schema", {"type": "object"})}}
             for t in obj.get("tools") or [] if isinstance(t, dict) and t.get("name")]
    if tools:
        r["tools"] = tools
        tc = obj.get("tool_choice") or {}
        if tc.get("type") == "any":
            r["tool_choice"] = "required"
        elif tc.get("type") == "tool":
            r["tool_choice"] = {"type": "function", "function": {"name": tc.get("name")}}
        elif tc.get("type") == "none":
            r["tool_choice"] = "none"
    return r


def chat_to_message(d, req):
    """Chat Completions result -> (Anthropic message dict, None) or (None, (status, type, message))."""
    if isinstance(d.get("error"), dict):
        e = d["error"]
        return None, (502, "api_error", e.get("message") or e.get("code") or "upstream error")
    ch = (d.get("choices") or [{}])[0]
    m = ch.get("message") or {}
    content = []
    text = m.get("content")
    if isinstance(text, list):
        text = "".join(c.get("text", "") for c in text if isinstance(c, dict))
    if isinstance(text, str) and text.strip():
        content.append({"type": "text", "text": text})
    for i, c in enumerate(m.get("tool_calls") or []):
        f = c.get("function") or {}
        try:
            args = json.loads(f.get("arguments") or "{}")
        except ValueError:
            args = {}
        content.append({"type": "tool_use", "id": c.get("id") or "call_%d" % i, "name": f.get("name"),
                        "input": args if isinstance(args, dict) else {}})
    tool = any(b["type"] == "tool_use" for b in content)
    fr = ch.get("finish_reason")
    u = d.get("usage") or {}
    return {"id": "msg_" + (d.get("id") or "x")[:24], "type": "message", "role": "assistant",
            "model": req["model"], "content": content or [{"type": "text", "text": ""}],
            "stop_reason": "tool_use" if tool else "refusal" if fr == "content_filter" else "max_tokens" if fr == "length" else "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": u.get("prompt_tokens") or _tokens(req.get("messages", [])),
                      "output_tokens": u.get("completion_tokens") or _tokens(content)}}, None


def handle(h, cfg, obj, tok, model, kind):
    """Serve one /v1/messages (or count_tokens) request on handler `h` via /responses or /chat/completions; return the
    status sent. `kind` is endpoint()'s answer for the model; only non-native ('responses'/'chat') models reach here."""
    def send(status, body, ctype="application/json"):
        h.send_response(status)
        h.send_header("content-type", ctype)
        h.send_header("content-length", str(len(body)))
        h.send_header("connection", "close")
        h.end_headers()
        h.wfile.write(body)
        h.close_connection = True
        return status

    def fail(status, etype, message):
        return send(status, json.dumps({"type": "error", "error": {"type": etype, "message": message}}).encode())

    chat = kind == "chat"
    req = to_chat(obj) if chat else to_responses(obj)
    if h.path.split("?")[0].endswith("/count_tokens"):
        return send(200, json.dumps({"input_tokens": _tokens(req["messages" if chat else "input"]) + _tokens(req.get("tools", []))}).encode())
    u, conn = _conn(cfg, 900)
    try:
        conn.request("POST", u.path.rstrip("/") + ("/chat/completions" if chat else "/responses"), json.dumps(req),
                     dict(HEADERS, authorization="Bearer " + tok, **{"content-type": "application/json"}))
        r = conn.getresponse()
        raw = r.read()
        d = json.loads(raw)
    except (OSError, ValueError, http.client.HTTPException) as e:
        return fail(502, "api_error", "Copilot request failed: %s" % e)
    finally:
        conn.close()
    if r.status != 200:
        e = d.get("error") if isinstance(d, dict) else None
        msg = e.get("message") if isinstance(e, dict) else raw[:300].decode("utf8", "replace")
        etype = {400: "invalid_request_error", 401: "authentication_error", 403: "permission_error", 404: "not_found_error",
                 413: "request_too_large", 429: "rate_limit_error", 503: "overloaded_error"}.get(r.status, "api_error")
        return fail(r.status, etype, str(msg))
    msg, err = (chat_to_message if chat else to_message)(d, obj)
    if err:
        return fail(*err)
    if obj.get("stream"):
        return send(200, sse(msg), "text/event-stream")
    return send(200, json.dumps(msg).encode())
