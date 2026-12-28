"""Primary display in Quartz points. The isolated test never instantiates Desktop."""

import asyncio
import ctypes
import io
import subprocess
import tempfile
from pathlib import Path

import AppKit as A
import Quartz as Q
from PIL import Image

KEYS = dict(zip("asdfhgzxcv bqwerty123465=97-80]ou[ip", range(36)))
KEYS.update(dict(zip(["return", "l", "j", "'", "k", ";", "\\", ",", "/", "n",
                      "m", ".", "tab", "space", "\x60", "delete"], range(36, 52))))
KEYS.update(escape=53, cmd=55, shift=56, option=58, control=59, fn=63,
            home=115, pageup=116, forwarddelete=117, end=119, pagedown=121,
            left=123, right=124, down=125, up=126)
KEYS.update({f"f{i}": code for i, code in enumerate(
    [122,120,99,118,96,97,98,100,101,109,103,111], 1)})
ALIASES = {"ctrl":"control", "alt":"option", "command":"cmd", "meta":"cmd",
           "commandorcontrol":"cmd", "enter":"return", "esc":"escape",
           "backspace":"delete", "plus":"=", "+":"=", "minus":"-", "equal":"="}
MODS = {"cmd":Q.kCGEventFlagMaskCommand, "shift":Q.kCGEventFlagMaskShift,
        "control":Q.kCGEventFlagMaskControl, "option":Q.kCGEventFlagMaskAlternate,
        "fn":Q.kCGEventFlagMaskSecondaryFn}


def key_names(keys):
    result = []
    for key in keys:
        name = key.lower().removeprefix("arrow")
        name = ALIASES.get(name, name)
        if name == " " or name not in KEYS:
            raise ValueError("Unknown macOS key")
        result.append(name)
    return result


def bounds():
    display = Q.CGMainDisplayID()
    r = Q.CGDisplayBounds(display)
    return display, int(r.size.width), int(r.size.height)


def point(xy, width, height):
    x, y = xy
    if not (0 <= x <= 999 and 0 <= y <= 999):
        raise ValueError("Point outside image")
    return (x*(width-1)/999, y*(height-1)/999)


def esc():
    return Q.CGEventSourceKeyState(Q.kCGEventSourceStateHIDSystemState, 53)


def capture():
    # screencapture works on current macOS without deprecated CGDisplayCreateImage.
    with tempfile.TemporaryDirectory() as d:
        dest = Path(d) / "frame.png"
        subprocess.run(["/usr/sbin/screencapture", "-x", "-m", "-t", "png", str(dest)],
                       timeout=6, check=True)
        with Image.open(dest) as im:
            im.thumbnail((1920, 1920), Image.Resampling.LANCZOS)
            out = io.BytesIO()
            im.convert("RGB").save(out, format="PNG", compress_level=2)
            return out.getvalue()


def check_keyboard_target():
    app = A.NSWorkspace.sharedWorkspace().frontmostApplication()
    if app is None or app.bundleIdentifier() in {
        "com.apple.Terminal", "com.googlecode.iterm2", "com.mitchellh.ghostty"
    }:
        raise RuntimeError("Focus a demo application before sending keyboard input.")


class Desktop:
    def __init__(self):
        if not Q.CGPreflightScreenCaptureAccess() or not Q.CGPreflightPostEventAccess():
            raise PermissionError("Enable Screen Recording and Accessibility for the terminal, then reopen it.")
        self.secure = ctypes.CDLL("/System/Library/Frameworks/Carbon.framework/Carbon").IsSecureEventInputEnabled
        self.secure.restype = ctypes.c_bool
        self.display = bounds()
        self.keys = []
        self.left = None

    def check(self):
        if esc() or bounds() != self.display or self.secure():
            raise RuntimeError("Esc, display change or secure input. Stopped.")

    async def screenshot(self):
        self.check()
        frame = await asyncio.to_thread(capture)
        self.check()
        return frame

    def location(self, xy=None):
        _, w, h = self.display
        if xy is not None:
            return point(xy, w, h)
        x, y = Q.CGEventGetLocation(Q.CGEventCreate(None))
        if not (0 <= x < w and 0 <= y < h):
            raise ValueError("Pointer outside the main display")
        return x, y

    def post(self, ev):
        if ev is None:
            raise RuntimeError("Could not create event")
        flags = 0
        for key in self.keys:
            flags |= MODS.get(key, 0)
        Q.CGEventSetFlags(ev, flags)
        Q.CGEventPost(Q.kCGSessionEventTap, ev)

    def mouse(self, kind, pos, button=0, count=0):
        event = Q.CGEventCreateMouseEvent(None, kind, pos, button)
        if count:
            Q.CGEventSetIntegerValueField(event, Q.kCGMouseEventClickState, count)
        self.post(event)

    def key(self, name, down):
        if down == (name in self.keys):
            return
        if down:
            self.keys.append(name)
        else:
            self.keys.remove(name)
        self.post(Q.CGEventCreateKeyboardEvent(None, KEYS[name], down))

    @property
    def holding(self):
        return bool(self.keys) or self.left is not None

    def release(self):
        if self.left is not None:
            self.mouse(Q.kCGEventLeftMouseUp, self.left, count=1)
            self.left = None
        for key in reversed(self.keys.copy()):
            self.key(key, False)

    async def perform(self, name, args):
        self.check()
        if name in ("Type", "Hotkey", "KeyDown"):
            check_keyboard_target()
        if name == "Copy":
            board = A.NSPasteboard.generalPasteboard()
            board.clearContents()
            if not board.setString_forType_(args["content"], A.NSPasteboardTypeString):
                raise RuntimeError("Clipboard unavailable")
        elif name == "Type":
            if self.keys:
                raise ValueError("Release keys before typing")
            pid = A.NSWorkspace.sharedWorkspace().frontmostApplication().processIdentifier()
            for i, char in enumerate(args.get("content", "").replace("\r\n", "\n").replace("\r", "\n")):
                if i % 8 == 0:
                    await asyncio.sleep(.005)
                    self.check()
                if A.NSWorkspace.sharedWorkspace().frontmostApplication().processIdentifier() != pid:
                    raise RuntimeError("Focus changed while typing")
                if char in "\n\t":
                    key = "return" if char == "\n" else "tab"
                    self.key(key, True)
                    self.key(key, False)
                else:
                    for down in (True, False):
                        event = Q.CGEventCreateKeyboardEvent(None, 0, down)
                        Q.CGEventKeyboardSetUnicodeString(event, len(char.encode("utf-16-le"))//2, char)
                        self.post(event)
        elif name in ("Hotkey", "KeyDown", "KeyUp"):
            keys = key_names(args["keys"])
            for _ in range(args.get("repeat", 1)):
                self.check()
                if name == "Hotkey":
                    check_keyboard_target()
                before = self.keys.copy()
                for key in keys:
                    self.key(key, name != "KeyUp")
                if name == "Hotkey":
                    for key in reversed(keys):
                        if key not in before:
                            self.key(key, False)
                await asyncio.sleep(.015)
        elif name == "Swipe":
            pos = self.location()
            amount = args["amount"]
            horizontal = args["axis"] == "horizontal"
            ev = Q.CGEventCreateScrollWheelEvent(None, Q.kCGScrollEventUnitPixel,
                                                2, 0 if horizontal else amount,
                                                -amount if horizontal else 0)
            Q.CGEventSetLocation(ev, pos)
            self.post(ev)
        elif name == "Drag":
            if self.left is not None:
                raise ValueError("Mouse already down")
            start, end = self.location(args.get("start")), self.location(args["end"])
            self.left = start
            self.mouse(Q.kCGEventLeftMouseDown, start, count=1)
            for i in range(1, 21):
                await asyncio.sleep(.015)
                self.check()
                self.left = tuple(a+(b-a)*i/20 for a, b in zip(start, end))
                self.mouse(Q.kCGEventLeftMouseDragged, self.left)
            self.mouse(Q.kCGEventLeftMouseUp, end, count=1)
            self.left = None
        else:
            pos = self.location(args.get("point"))
            if name == "MouseUp":
                if self.left is None:
                    raise ValueError("Mouse not held")
                self.mouse(Q.kCGEventLeftMouseUp, pos, count=1)
                self.left = None
            elif name == "Hover":
                self.mouse(Q.kCGEventMouseMoved if self.left is None else Q.kCGEventLeftMouseDragged, pos)
                if self.left is not None:
                    self.left = pos
            elif self.left is not None:
                raise ValueError("Mouse already down")
            elif name == "MouseDown":
                self.left = pos
                self.mouse(Q.kCGEventLeftMouseDown, pos, count=1)
            else:
                button, down, up, count = {
                    "Click": (0, 1, 2, 1), "DoubleClick": (0, 1, 2, 2),
                    "TripleClick": (0, 1, 2, 3), "RightClick": (1, 3, 4, 1),
                    "MiddleClick": (2, 25, 26, 1),
                }[name]
                for i in range(1, count+1):
                    self.mouse(down, pos, button, i)
                    self.mouse(up, pos, button, i)
