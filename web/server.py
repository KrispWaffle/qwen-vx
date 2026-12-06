#!/usr/bin/env python3
"""Web chat server for Qwen4-35B-A3B running natively in Vx (`qwen-rtx5070 --session`).

Keeps one persistent Vx session alive over two named pipes so the model weights,
8-core AVX-512 CPU MoE worker pool, and live DeltaNet + KV + PLE state stay hot
across turns. Streams replies to browsers via Server-Sent Events (SSE).
"""
import argparse
import codecs
import fcntl
import json
import os
import re
import select
import signal
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HTML_PATH = Path(__file__).resolve().parent / "index.html"
DONE_RE = re.compile(
    rb"^done prompt=(\d+) reused=(\d+) ran=(\d+) generated=(\d+) prompt_us=(\d+) us_per_token=(\d+)"
    rb"(?: finish=(eos|length|stop))?(?: accepted=(\d+) drafted=(\d+))?"
)


def query_vram_mib():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=2,
        ).strip()
        return int(out.splitlines()[0])
    except Exception:
        return None


VALID_EFFORTS = ("off", "low", "high", "xhigh")


def normalize_effort(effort, think=False):
    if effort in VALID_EFFORTS:
        return effort
    if effort == "none":
        return "off"
    if effort == "medium":
        return "high"
    return "high" if think else "off"


def _flatten_content(content):
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for item in content:
            if isinstance(item, str):
                out.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                out.append(str(item.get("text", "")))
        return "".join(out)
    return str(content)


def build_qwen4_prompt_from_messages(messages, effort):
    """Formats OpenAI `messages` using Qwen4's exact chat protocol for 100% KV/MTP reuse."""
    effort = normalize_effort(effort)
    sys_parts = []
    conv = []
    for msg in messages:
        role = str(msg.get("role", "user"))
        text = _flatten_content(msg.get("content", ""))
        if role in ("system", "developer"):
            if text.strip():
                sys_parts.append(text.strip())
        else:
            conv.append((role, text, msg.get("reasoning_content")))
    sys_body = f"Reasoning effort is set to {effort}."
    if sys_parts:
        sys_body = f"{sys_body}\n\n" + "\n\n".join(sys_parts)
    parts = [f"<|im_start|>system\n{sys_body}<|im_end|>\n"]
    for role, text, reasoning in conv:
        if role == "assistant":
            if reasoning:
                body = f"<think>{reasoning}</think>{text}"
            elif "<think>" in text:
                body = text
            else:
                body = f"<think></think>{text}"
            parts.append(f"<|im_start|>assistant\n{body}<|im_end|>\n")
        else:
            parts.append(f"<|im_start|>{role}\n{text}<|im_end|>\n")
    prefix = "<think></think>" if effort == "off" else "<think>"
    parts.append(f"<|im_start|>assistant\n{prefix}")
    return "".join(parts)


def build_qwen4_prompt(history, new_message, effort, system_prompt):
    """Formats conversation using Qwen4's exact chat protocol (`encoding_qwen4.py`) so each
    turn strictly extends the previous turn's token prefix for 100% state reuse."""
    effort = normalize_effort(effort)
    sys_body = f"Reasoning effort is set to {effort}."
    if system_prompt and system_prompt.strip():
        sys_body = f"{sys_body}\n\n{system_prompt.strip()}"
    parts = [f"<|im_start|>system\n{sys_body}<|im_end|>\n"]
    for turn in history:
        u = turn.get("user", "")
        raw = turn.get("raw_reply", "")
        t_effort = normalize_effort(turn.get("effort"), bool(turn.get("think", False)))
        prefix = "<think></think>" if t_effort == "off" else "<think>"
        parts.append(
            f"<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n{prefix}{raw}<|im_end|>\n"
        )
    prefix = "<think></think>" if effort == "off" else "<think>"
    parts.append(f"<|im_start|>user\n{new_message}<|im_end|>\n<|im_start|>assistant\n{prefix}")
    return "".join(parts)


class VxSession:
    def __init__(
        self,
        binary,
        weights,
        tokenizer,
        context,
        cpu_moe,
        threads,
        kv_q4=False,
        mtp_weights="",
        mtp="",
        mtp_vocab=0,
    ):
        self.binary = str(binary)
        self.weights = str(weights)
        self.tokenizer = str(tokenizer)
        self.context = int(context)
        self.cpu_moe = int(cpu_moe)
        self.threads = int(threads)
        self.kv_q4 = bool(kv_q4)
        self.mtp_weights = str(mtp_weights or "")
        self.mtp = str(mtp or "")
        self.mtp_vocab = int(mtp_vocab or 0)
        self.lock = threading.Lock()
        self.busy = False
        self.ready = False
        self.loading = True
        self.load_error = None
        self.cached_tokens = 0
        self.dir = None
        self.proc = None
        self.req_fd = None
        self.rep_fd = None
        self.stop_path = None
        self.log_file = None

    def request_stop(self):
        path = self.stop_path
        if path:
            try:
                Path(path).touch()
                return True
            except Exception:
                return False
        return False

    def _clear_stop(self):
        path = self.stop_path
        if path:
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass

    def start(self):
        self.close()
        self.loading = True
        self.ready = False
        self.load_error = None
        self.cached_tokens = 0
        self.dir = tempfile.TemporaryDirectory(prefix="qwen-vx-web-")
        req_path = os.path.join(self.dir.name, "requests")
        rep_path = os.path.join(self.dir.name, "replies")
        self.stop_path = os.path.join(self.dir.name, "stop")
        os.mkfifo(req_path)
        os.mkfifo(rep_path)
        log_path = os.path.join(self.dir.name, "vx.log")
        self.log_file = open(log_path, "wb")
        cmd = [
            self.binary,
            self.weights,
            "--tokenizer",
            self.tokenizer,
            "--session",
            "--context",
            str(self.context),
            "--requests",
            req_path,
            "--replies",
            rep_path,
            "--stop-file",
            self.stop_path,
            "--cpu-moe",
            str(self.cpu_moe),
            "--threads",
            str(self.threads),
        ]
        if self.kv_q4:
            cmd.append("--kv-q4")
        if self.mtp_weights:
            cmd.extend(["--mtp-weights", self.mtp_weights])
        if self.mtp:
            cmd.extend(["--mtp", self.mtp])
        if self.mtp_vocab > 0:
            cmd.extend(["--mtp-vocab", str(self.mtp_vocab)])
        env = {**os.environ, "VX_ENABLE_CPU_FALLBACK": "0"}
        t0 = time.time()
        print(f"[vx-web] starting session: {' '.join(cmd)}", flush=True)
        self.proc = subprocess.Popen(cmd, stdout=self.log_file, stderr=subprocess.STDOUT, env=env)
        try:
            # Open replies FIFO non-blocking so a child crash before ready never hangs.
            raw_rep = os.open(rep_path, os.O_RDONLY | os.O_NONBLOCK)
            try:
                line_buf = bytearray()
                while True:
                    rlist, _, _ = select.select([raw_rep], [], [], 0.2)
                    if rlist:
                        chunk = os.read(raw_rep, 256)
                        if chunk:
                            line_buf += chunk
                            if b"\n" in line_buf:
                                break
                            continue
                    rc = self.proc.poll()
                    if rc is not None:
                        self.log_file.flush()
                        err_txt = Path(log_path).read_text(errors="replace").strip()[-400:]
                        raise RuntimeError(f"Vx exited ({rc}) before ready: {err_txt}")
                flags = fcntl.fcntl(raw_rep, fcntl.F_GETFL)
                fcntl.fcntl(raw_rep, fcntl.F_SETFL, flags & ~os.O_NONBLOCK)
            except Exception:
                os.close(raw_rep)
                raise
            self.rep_fd = os.fdopen(raw_rep, "rb", buffering=0)
            line = bytes(line_buf).split(b"\n", 1)[0]
            if not line.startswith(b"ready "):
                raise RuntimeError(f"session failed to start: {line!r}")
            self.req_fd = open(req_path, "wb", buffering=0)
            self.ready = True
            self.loading = False
            print(
                f"[vx-web] session ready in {time.time() - t0:.2f}s ({line.decode('utf-8', 'replace')})",
                flush=True,
            )
        except Exception as exc:
            self.load_error = str(exc)
            self.loading = False
            self.ready = False
            print(f"[vx-web] session start error: {exc}", flush=True)
            raise

    def _read_line(self):
        buf = bytearray()
        while True:
            b = self.rep_fd.read(1)
            if not b or b == b"\n":
                return bytes(buf)
            buf += b

    def ensure_alive(self):
        if self.proc is None or self.proc.poll() is not None or not self.ready:
            self.start()

    def reset(self):
        with self.lock:
            self.ensure_alive()
            self.req_fd.write(b"reset\n")
            while True:
                b = self.rep_fd.read(1)
                if not b or b == b"\0":
                    break
            line = self._read_line()
            if not line.startswith(b"ok "):
                raise RuntimeError(line.decode("utf-8", "replace"))
            self.cached_tokens = 0
            return True

    def stream_generate(self, prompt_text, max_tokens, think, emit):
        """Sends `generate` to the persistent Vx session and invokes `emit(event_dict)` live."""
        with self.lock:
            self.busy = True
            try:
                self.ensure_alive()
                self._clear_stop()
                steps = self.context if (max_tokens is None or int(max_tokens) <= 0) else int(max_tokens)
                data = prompt_text.encode("utf-8")
                self.req_fd.write(f"generate {steps} {len(data)}\n".encode() + data)

                decoder = codecs.getincrementaldecoder("utf-8")("replace")
                raw_chunks = []
                in_think = bool(think)
                pending = ""
                close_tag = "</think>"

                def flush_text(chunk, final=False):
                    nonlocal in_think, pending
                    if not chunk and not final:
                        return
                    if not in_think:
                        if chunk:
                            emit({"type": "delta", "text": chunk})
                        return
                    pending += chunk
                    idx = pending.find(close_tag)
                    if idx != -1:
                        before = pending[:idx]
                        after = pending[idx + len(close_tag) :]
                        if before:
                            emit({"type": "think", "text": before})
                        in_think = False
                        pending = ""
                        if after:
                            emit({"type": "delta", "text": after})
                        return
                    if final:
                        if pending:
                            emit({"type": "think", "text": pending})
                            pending = ""
                        return
                    # Hold back up to len("</think>") - 1 chars in case the tag spans chunks.
                    keep = len(close_tag) - 1
                    if len(pending) > keep:
                        emit({"type": "think", "text": pending[:-keep]})
                        pending = pending[-keep:]

                buf = bytearray()
                while True:
                    b = self.rep_fd.read(1)
                    if not b:
                        self.ready = False
                        raise RuntimeError("Vx session exited unexpectedly during generation")
                    if b == b"\0":
                        break
                    buf += b
                    # Flush on any valid UTF-8 boundary (ASCII or completed multi-byte sequence).
                    if (b[0] & 0x80) == 0 or len(buf) >= 4:
                        text = decoder.decode(bytes(buf), final=False)
                        buf.clear()
                        if text:
                            raw_chunks.append(text)
                            flush_text(text)

                tail = decoder.decode(bytes(buf), final=True)
                if tail:
                    raw_chunks.append(tail)
                    flush_text(tail)
                flush_text("", final=True)

                status_line = self._read_line()
                m = DONE_RE.match(status_line)
                if not m:
                    msg = status_line.decode("utf-8", "replace")
                    emit({"type": "error", "message": msg})
                    return
                prompt_toks, reused_toks, ran_toks, gen_toks, prompt_us, tok_us = map(
                    int, m.groups()[:6]
                )
                finish = (m.group(7) or b"eos").decode("ascii")
                mtp_accepted = int(m.group(8)) if m.group(8) is not None else None
                mtp_drafted = int(m.group(9)) if m.group(9) is not None else None
                self.cached_tokens = reused_toks + ran_toks + max(0, gen_toks - 1)
                ms_per_tok = tok_us / 1000.0
                tok_per_s = (1000.0 / ms_per_tok) if ms_per_tok > 0 else 0.0
                stats = {
                    "prompt": prompt_toks,
                    "reused": reused_toks,
                    "ran": ran_toks,
                    "generated": gen_toks,
                    "prompt_ms": round(prompt_us / 1000.0, 1),
                    "ms_per_token": round(ms_per_tok, 2),
                    "tok_per_s": round(tok_per_s, 1),
                }
                if mtp_accepted is not None and mtp_drafted is not None:
                    stats["mtp_accepted"] = mtp_accepted
                    stats["mtp_drafted"] = mtp_drafted
                emit(
                    {
                        "type": "done",
                        "raw_reply": "".join(raw_chunks),
                        "finish": finish,
                        "stats": stats,
                    }
                )
            finally:
                self._clear_stop()
                self.busy = False

    def close(self):
        for fd in (self.req_fd, self.rep_fd):
            if fd is not None:
                try:
                    fd.close()
                except Exception:
                    pass
        self.req_fd = None
        self.rep_fd = None
        self.stop_path = None
        if self.proc is not None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=5)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
            self.proc = None
        if self.log_file is not None:
            try:
                self.log_file.close()
            except Exception:
                pass
            self.log_file = None
        if self.dir is not None:
            try:
                self.dir.cleanup()
            except Exception:
                pass
            self.dir = None
        self.ready = False


SESSION = None
MODEL_ID = "qwen4-35b-a3b"
MODEL_LABEL = "Qwen4-35B-A3B (Q4_0_Q6 + MTP · Vx)"


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        sys.stderr.write(f"[vx-web] {self.address_string()} - {fmt % args}\n")

    def _send_cors_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

    def _send_json(self, code, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self._send_cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self._send_cors_headers()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            body = HTML_PATH.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            return
        if path == "/api/status":
            self._send_json(
                200,
                {
                    "ready": SESSION.ready,
                    "loading": SESSION.loading,
                    "busy": SESSION.busy,
                    "error": SESSION.load_error,
                    "model": MODEL_LABEL,
                    "context": SESSION.context,
                    "cpu_moe": SESSION.cpu_moe,
                    "threads": SESSION.threads,
                    "kv_q4": SESSION.kv_q4,
                    "mtp": SESSION.mtp if SESSION.mtp_weights else "",
                    "cached_tokens": SESSION.cached_tokens,
                    "vram_mib": query_vram_mib(),
                },
            )
            return
        if path in ("/v1/models", "/models"):
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": MODEL_ID,
                            "object": "model",
                            "created": int(time.time()),
                            "owned_by": "vx",
                            "max_model_len": SESSION.context,
                        }
                    ],
                },
            )
            return
        if path == "/health":
            code = 200 if SESSION.ready else 503
            self._send_json(code, {"status": "ok" if SESSION.ready else "loading"})
            return
        self._send_json(404, {"error": "not found"})

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            req = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            self._send_json(400, {"error": f"invalid json: {exc}"})
            return

        if path == "/api/stop":
            stopped = SESSION.request_stop()
            self._send_json(200, {"ok": True, "stopped": stopped})
            return

        if path == "/api/reset":
            try:
                SESSION.request_stop()
                SESSION.reset()
                self._send_json(200, {"ok": True})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
            return

        if path in ("/v1/chat/completions", "/chat/completions"):
            messages = req.get("messages")
            if not isinstance(messages, list) or not messages:
                self._send_json(400, {"error": {"message": "messages must be a non-empty list"}})
                return
            kwargs = req.get("chat_template_kwargs") or {}
            enable_thinking = bool(kwargs.get("enable_thinking", req.get("enable_thinking", False)))
            effort = normalize_effort(req.get("reasoning_effort"), enable_thinking)
            think = effort != "off"
            raw_max = req.get("max_completion_tokens", req.get("max_tokens", 0))
            if raw_max in (None, "", 0, "0"):
                max_tokens = 0
            else:
                max_tokens = max(1, min(int(raw_max), SESSION.context))
            stream = bool(req.get("stream", False))
            model_name = str(req.get("model") or MODEL_ID)
            prompt = build_qwen4_prompt_from_messages(messages, effort)
            cid = f"chatcmpl-{int(time.time() * 1000)}"
            created = int(time.time())

            if stream:
                self.send_response(200)
                self._send_cors_headers()
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.send_header("X-Accel-Buffering", "no")
                self.end_headers()

                client_alive = True

                def send_chunk(obj):
                    nonlocal client_alive
                    if not client_alive:
                        return
                    frame = f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")
                    try:
                        self.wfile.write(frame)
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        client_alive = False
                        SESSION.request_stop()

                send_chunk(
                    {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                    }
                )

                def emit_oai(ev):
                    t = ev.get("type")
                    if t == "think":
                        send_chunk(
                            {
                                "id": cid,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_name,
                                "choices": [
                                    {"index": 0, "delta": {"reasoning_content": ev["text"]}, "finish_reason": None}
                                ],
                            }
                        )
                    elif t == "delta":
                        send_chunk(
                            {
                                "id": cid,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_name,
                                "choices": [
                                    {"index": 0, "delta": {"content": ev["text"]}, "finish_reason": None}
                                ],
                            }
                        )
                    elif t == "done":
                        st = ev.get("stats", {})
                        fr = "length" if ev.get("finish") == "length" else "stop"
                        send_chunk(
                            {
                                "id": cid,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_name,
                                "choices": [{"index": 0, "delta": {}, "finish_reason": fr}],
                                "usage": {
                                    "prompt_tokens": st.get("prompt", 0),
                                    "completion_tokens": st.get("generated", 0),
                                    "total_tokens": st.get("prompt", 0) + st.get("generated", 0),
                                },
                                "timings": st,
                            }
                        )
                    elif t == "error":
                        send_chunk({"error": {"message": ev.get("message", "session error")}})

                try:
                    SESSION.stream_generate(prompt, max_tokens, think, emit_oai)
                except Exception as exc:
                    send_chunk({"error": {"message": str(exc)}})
                if client_alive:
                    try:
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                return

            think_parts = []
            delta_parts = []
            done_ev = None
            err_msg = None

            def collect_oai(ev):
                nonlocal done_ev, err_msg
                t = ev.get("type")
                if t == "think":
                    think_parts.append(ev["text"])
                elif t == "delta":
                    delta_parts.append(ev["text"])
                elif t == "done":
                    done_ev = ev
                elif t == "error":
                    err_msg = ev.get("message", "session error")

            try:
                SESSION.stream_generate(prompt, max_tokens, think, collect_oai)
            except Exception as exc:
                self._send_json(500, {"error": {"message": str(exc)}})
                return
            if err_msg is not None:
                self._send_json(400, {"error": {"message": err_msg}})
                return
            st = (done_ev or {}).get("stats", {})
            fr = "length" if (done_ev or {}).get("finish") == "length" else "stop"
            msg_obj = {"role": "assistant", "content": "".join(delta_parts)}
            if think_parts:
                msg_obj["reasoning_content"] = "".join(think_parts)
            self._send_json(
                200,
                {
                    "id": cid,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "message": msg_obj, "finish_reason": fr}],
                    "usage": {
                        "prompt_tokens": st.get("prompt", 0),
                        "completion_tokens": st.get("generated", 0),
                        "total_tokens": st.get("prompt", 0) + st.get("generated", 0),
                    },
                    "timings": st,
                },
            )
            return

        if path == "/api/chat":
            message = str(req.get("message", ""))
            if not message.strip():
                self._send_json(400, {"error": "empty message"})
                return
            history = req.get("history", [])
            effort = normalize_effort(req.get("effort"), bool(req.get("think", False)))
            think = effort != "off"
            system_prompt = str(req.get("system", ""))
            raw_max = req.get("max_tokens", 0)
            if raw_max in (None, "", "unlimited", 0, "0"):
                max_tokens = 0
            else:
                max_tokens = max(1, min(int(raw_max), SESSION.context))
            prompt = build_qwen4_prompt(history, message, effort, system_prompt)

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()

            client_alive = True

            def emit(event):
                nonlocal client_alive
                if not client_alive:
                    return
                frame = f"data: {json.dumps(event, ensure_ascii=False)}\n\n".encode("utf-8")
                try:
                    self.wfile.write(frame)
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    client_alive = False
                    SESSION.request_stop()

            try:
                SESSION.stream_generate(prompt, max_tokens, think, emit)
            except Exception as exc:
                emit({"type": "error", "message": str(exc)})
            return

        self._send_json(404, {"error": "not found"})


class Server(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def main():
    global SESSION
    parser = argparse.ArgumentParser(description="Qwen4-35B-A3B Vx Web Chat Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8772)
    parser.add_argument("--binary", default=str(ROOT / "qwen-rtx5070"))
    parser.add_argument("--weights", default=os.path.expanduser("~/models/qwen4-35b-q4q6-ple4.vxw"))
    parser.add_argument("--tokenizer", default=os.path.expanduser("~/models/qwen4-35b.vxt"))
    parser.add_argument("--context", type=int, default=262144)
    parser.add_argument("--cpu-moe", type=int, default=22)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--kv-q4", action="store_true", default=False)
    parser.add_argument("--mtp-weights", default="")
    parser.add_argument("--mtp", default="")
    parser.add_argument("--mtp-vocab", type=int, default=0)
    args = parser.parse_args()

    SESSION = VxSession(
        args.binary,
        args.weights,
        args.tokenizer,
        args.context,
        args.cpu_moe,
        args.threads,
        kv_q4=args.kv_q4,
        mtp_weights=args.mtp_weights,
        mtp=args.mtp,
        mtp_vocab=args.mtp_vocab,
    )

    def handle_sig(signum, _frame):
        print(f"[vx-web] received signal {signum}, shutting down...", flush=True)
        SESSION.close()
        os._exit(0)

    signal.signal(signal.SIGTERM, handle_sig)
    signal.signal(signal.SIGINT, handle_sig)

    # Start Vx session in background so HTTP / and /api/status respond immediately while loading.
    threading.Thread(target=SESSION.start, daemon=True).start()

    httpd = Server((args.host, args.port), Handler)
    print(f"[vx-web] listening on http://{args.host}:{args.port}", flush=True)
    try:
        httpd.serve_forever()
    finally:
        SESSION.close()


if __name__ == "__main__":
    main()
