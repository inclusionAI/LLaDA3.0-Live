"""Local protocol and execution tests. Set VENUS_REPO to run with no public downloads."""

import asyncio
import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

import aiohttp
import aiohttp.test_utils
from aiohttp import web

from bridge import Bridge
from contract import get_contract
from desktop import Runner, endpoint, parse_batch
from live_audio import BLOCK, Live, check_ready
from macos import Desktop, Q, point


def reply(*ops):
    calls = [dict(type="function", id=f"step-{i}", function=dict(name=name, arguments=json.dumps(args)))
             for i, (name, args) in enumerate(ops)]
    return dict(choices=[dict(message=dict(tool_calls=calls), finish_reason="tool_calls")])


def event(seq, text):
    return dict(seq=seq, state="response", delegations=[dict(content=text)])


class FakeView:
    def __init__(self):
        self.actions = []
        self.frames = 0

    async def screenshot(self):
        self.frames += 1
        return b"\x89PNG\r\n\x1a\n" + bytes([self.frames])

    async def perform(self, name, args):
        self.actions.append((name, args))

    def release(self):
        pass


class Tests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.repo = get_contract(os.getenv("VENUS_REPO"))
        self.view = FakeView()

    def test_ignore_incomplete_decisions(self):
        for fields in (
            dict(type="text"), dict(state="listen"), dict(state="silence"),
            dict(protocol_errors=["invalid"]), dict(delegations=[]),
            dict(delegations=["valid", {}]), dict(delegations=[" "]),
        ):
            self.assertIsNone(Bridge().receive({**event(1, "task"), **fields}))

    def test_batch_order_and_replay(self):
        bridge = Bridge()
        item = dict(event(3, "task"), delegations=["first", "second"])
        request = bridge.receive(item)
        self.assertEqual(request.goals, ("first", "second"))
        self.assertIsNone(bridge.receive(item))
        self.assertIsNone(bridge.receive(event(2, "old")))
        self.assertTrue(bridge.current(request))
        bridge.receive(event(4, "updated"))
        self.assertFalse(bridge.current(request))

    async def test_supersede_mid_batch(self):
        async def infer(body):
            if self.view.actions:
                return reply(("Finished", {}))
            return reply(("Click", {"point": [5, 5]}), ("Type", {"content": "stale"}))

        runner = Runner(self.view, self.repo, "fake", infer)

        async def perform(name, args):
            self.view.actions.append(name)
            runner.accept(event(2, "revised"))

        self.view.perform = perform
        runner.accept(event(1, "task"))
        await asyncio.gather(runner.worker, return_exceptions=True)
        await runner.worker
        self.assertEqual(self.view.actions, ["Click"])
        await runner.close()

    def test_endpoints(self):
        for url in ["http://example.org", "http://user@localhost", "https://example.org/api?test=1"]:
            with self.assertRaises(ValueError):
                endpoint(url, "http")
        endpoint("ws://127.0.0.1:18777", "ws")
        with self.assertRaises(RuntimeError):
            check_ready(dict(type="ready", chunk_ms=400, sample_rate=16000, preview_only=False), True)

    async def test_invalid_batch(self):
        runner = Runner(self.view, self.repo, "fake", None)
        tools = runner.payload(runner.bridge.receive(event(0, "write")), await self.view.screenshot())[0]["tools"]
        for bad in [("Click", {"point":[1000, 0]}), ("Screenshot", {"path":"file"}),
                    ("Hotkey", {"keys":["not-a-key"]}), ("Unknown", {})]:
            with self.assertRaises(ValueError):
                parse_batch(reply(("Click", {"point":[0, 0]}), bad), tools)
        truncated = reply(("Click", {}))
        truncated["choices"][0]["finish_reason"] = "length"
        with self.assertRaises(ValueError):
            parse_batch(truncated, tools)

    async def test_revision_and_stop(self):
        started = asyncio.Event()

        async def infer(body):
            if "old task" in body["messages"][0]["content"]:
                started.set()
                try:
                    await asyncio.sleep(5)
                except asyncio.CancelledError:
                    return reply(("Type", {"content":"stale"}))
            if self.view.actions:
                return reply(("Finished", {}))
            return reply(("Type", {"content":"revised"}))

        runner = Runner(self.view, self.repo, "fake", infer)
        runner.accept(event(0, "old task"))
        await asyncio.wait_for(started.wait(), 2)
        runner.accept(event(1, "new task"))
        await runner.worker
        runner.accept(event(2, "【停止】"))
        await runner.close()
        self.assertEqual(self.view.actions, [("Type", {"content":"revised"})])
        self.assertIsNone(runner.bridge.active)

    async def test_history_and_post_action_frame(self):
        seen = []

        async def infer(body):
            seen.append(body["messages"])
            if len(seen) > 4:
                return reply(("Finished", {}))
            return reply(("Click", {"point":[50, 50]}), ("Screenshot", {}))

        runner = Runner(self.view, self.repo, "fake", infer)
        runner.accept(event(0, "Check all pages"))
        await runner.worker
        self.assertEqual(len(seen), 5)
        self.assertEqual(len(self.view.actions), 4)
        last = seen[-1]
        self.assertEqual(sum(m["role"]=="user" for m in last), 4)
        self.assertEqual(sum(m["role"]=="tool" for m in last), 6)
        self.assertNotEqual(seen[0][-1], seen[-1][-1])
        self.assertNotIn("password", last[0]["content"].lower())
        await runner.close()

    async def test_local_hf_and_web(self):
        fallback = Path(__file__).with_name("desktop_prompt.txt").read_text(encoding="utf-8")
        for gateway, ready, presets, override, expected in (
            (False, {}, {}, None, None),
            (False, {}, {}, "custom", "custom"),
            (True, {"delegation_mode": "preview"}, {"gui": "gui-prompt"}, None, "gui-prompt"),
            (True, {"delegation_mode": "preview", "preview_only": True}, {}, None, fallback),
            (True, {"preview_only": True}, {"gui": "gui-prompt"}, "custom", "custom"),
        ):
            observed = []
            async def status(req):
                return web.json_response({"system_prompt_presets": presets})

            async def handler(req):
                ws = web.WebSocketResponse()
                await ws.prepare(req)
                observed.append((req.headers.get("Origin"), await ws.receive_json()))
                await ws.send_json(dict(type="ready", chunk_ms=400, sample_rate=16000, **ready))
                observed.append(len(await ws.receive_bytes()))
                msg = event(0, "Check draft")
                if gateway:
                    msg.update(type="chunk", delegations=["Check draft"])
                await ws.send_json(msg)
                await ws.close()
                return ws

            app = web.Application()
            path = "/api/conversation" if gateway else "/"
            app.router.add_get(path, handler)
            app.router.add_get("/api/status", status)
            async with aiohttp.test_utils.TestServer(app) as server, aiohttp.ClientSession() as session:
                live = Live(str(server.make_url(path)).replace("http:", "ws:"), gateway, override)
                await live.connect(session)
                await live.ws.send_bytes(bytes(BLOCK))
                with self.assertRaises(ConnectionError):
                    await live.receive(observed.append)
            self.assertEqual(bool(observed[0][0]), gateway)
            self.assertEqual(observed[0][1].get("delegation_mode"), "preview" if gateway else None)
            self.assertEqual(observed[0][1].get("system_prompt"), expected)
            self.assertEqual(observed[1], 25600)
            self.assertEqual(Bridge().receive(observed[2]).goals, ("Check draft",))
            self.assertEqual(observed[2]["seq"], 0)

    async def test_close_protocol(self):
        for gateway, end in ((False, "end"), (True, "stop")):
            received = []

            async def handler(req):
                ws = web.WebSocketResponse()
                await ws.prepare(req)
                await ws.receive_json()
                await ws.send_json(dict(type="ready", chunk_ms=400, sample_rate=16000,
                                        preview_only=gateway))
                received.append(await ws.receive_json())
                await ws.close()
                return ws

            app = web.Application()
            app.router.add_get("/", handler)
            async with aiohttp.test_utils.TestServer(app) as server, aiohttp.ClientSession() as session:
                live = Live(str(server.make_url("/")).replace("http:", "ws:"), gateway, "custom")
                await live.connect(session)
                await live.close()
                self.assertEqual(received, [{"type": end}])

    async def test_mac_prompt(self):
        runner = Runner(self.view, self.repo, "fake", None)
        req = runner.bridge.receive(event(0, "Write (ctrl+x)"))
        body, _ = runner.payload(req, await self.view.screenshot())
        prompt = body["messages"][0]["content"]
        self.assertEqual(len(body["tools"]), 19)
        self.assertIn("(cmd+c)", prompt)
        with self.assertRaises(ValueError):
            runner.payload(req, b"invalid")
        self.assertIn("Write (ctrl+x)", prompt)
        self.assertIn("main display of macOS", prompt)
        await runner.close()

    async def test_quartz_no_posts(self):
        self.assertEqual(point([999,999],1440,900), (1439,899))
        device = Desktop.__new__(Desktop)
        device.keys, device.left, device.display = [], None, (1, 1440, 900)
        device.check = lambda: None
        with patch.object(Q, "CGEventPost") as post, patch("macos.check_keyboard_target"):
            await device.perform("DoubleClick", {"point":[500,500]})
            self.assertEqual([Q.CGEventGetIntegerValueField(c.args[1], Q.kCGMouseEventClickState)
                              for c in post.call_args_list], [1,1,2,2])
            await device.perform("KeyDown", {"keys":["shift"]})
            await device.perform("MouseDown", {"point":[20,20]})
            self.assertTrue(device.holding)
            device.release()
            self.assertFalse(device.holding)
            self.assertEqual(post.call_count, 8)


if __name__ == "__main__":

    unittest.main()
