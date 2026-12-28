"""Optional isolated AppKit trial. Only this synthetic view can receive a click."""

import asyncio
import time

import AppKit as A
import objc

from macos import point


class Target(A.NSView):
    clicked = pressed = False

    def isFlipped(self):
        return True

    def drawRect_(self, dirty):
        A.NSColor.whiteColor().setFill()
        A.NSRectFill(self.bounds())
        color = A.NSColor.systemGreenColor() if self.clicked else A.NSColor.systemBlueColor()
        color.setFill()
        A.NSRectFill(self.button)

    def mouseDown_(self, event):
        self.pressed = self.inside_(event)

    def mouseUp_(self, event):
        if self.pressed and self.inside_(event):
            self.clicked = True
            self.setNeedsDisplay_(True)
        self.pressed = False

    def inside_(self, event):
        return A.NSPointInRect(self.convertPoint_fromView_(event.locationInWindow(), None), self.button)


class ButtonWindow:
    def __init__(self):
        self.app = A.NSApplication.sharedApplication()
        self.app.setActivationPolicy_(A.NSApplicationActivationPolicyRegular)
        rect = A.NSMakeRect(0, 0, 800, 450)
        self.window = A.NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
            rect, A.NSWindowStyleMaskTitled, A.NSBackingStoreBuffered, False)
        self.view = Target.alloc().initWithFrame_(rect)
        self.view.button = A.NSMakeRect(442, 218, 220, 90)
        self.window.setContentView_(self.view)
        self.window.setTitle_("Live × Agent-Venus  |  Click the blue button")
        self.window.center()
        self.window.makeKeyAndOrderFront_(None)
        self.app.activateIgnoringOtherApps_(True)

    async def pump(self):
        while True:
            with objc.autorelease_pool():
                while event := self.app.nextEventMatchingMask_untilDate_inMode_dequeue_(
                        A.NSEventMaskAny, A.NSDate.distantPast(), A.NSDefaultRunLoopMode, True):
                    self.app.sendEvent_(event)
                self.app.updateWindows()
            await asyncio.sleep(.015)

    async def screenshot(self):
        self.view.displayIfNeeded()
        rect = self.view.bounds()
        image = self.view.bitmapImageRepForCachingDisplayInRect_(rect)
        self.view.cacheDisplayInRect_toBitmapImageRep_(rect, image)
        return bytes(image.representationUsingType_properties_(A.NSBitmapImageFileTypePNG, {}))

    async def perform(self, name, args):
        if name != "Click" or not args.get("point") or self.view.clicked:
            raise ValueError("Trial accepts one Click with a point.")
        xy = point(args["point"], 800, 450)
        if not self.window.isKeyWindow() or not A.NSPointInRect(xy, self.view.button):
            raise ValueError("Trial lost focus or the predicted point missed the target.")
        pos = self.view.convertPoint_toView_(xy, None)
        for kind in (A.NSEventTypeLeftMouseDown, A.NSEventTypeLeftMouseUp):
            event = A.NSEvent.mouseEventWithType_location_modifierFlags_timestamp_windowNumber_context_eventNumber_clickCount_pressure_(
                kind, pos, 0, time.monotonic(), self.window.windowNumber(), None, 1, 1, 1.0)
            self.window.sendEvent_(event)
        if not self.view.clicked:
            raise RuntimeError("Click did not reach the trial window.")
        print("WINDOW: received Click, button is green.", flush=True)

    def release(self):
        pass
