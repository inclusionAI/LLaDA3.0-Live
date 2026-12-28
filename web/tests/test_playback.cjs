// Run the actual browser scheduler with a controllable AudioContext clock.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const source = fs.readFileSync(path.join(__dirname, "../static/call.js"), "utf8");
const schedule = source.match(/^function schedule\(packet\) \{[\s\S]*?^\}/m)[0];
const starts = [];
const S = {
    epoch: 1,
    audioReceived: new Map(),
    nodes: new Set(),
    playSegments: new Map(),
    play: {
        currentTime: 0,
        state: "running",
        createBuffer: (_, samples, rate) => ({
            duration: samples / rate,
            copyToChannel() {},
        }),
        createBufferSource: () => ({
            connect() {},
            start: (at) => starts.push(at),
        }),
    },
};
const context = vm.createContext({ S, atob, record() {} });
vm.runInContext(schedule, context);
function frame(now, n, epoch = 1) {
    S.play.currentTime = now;
    context.schedule({
        epoch,
        type: "audio",
        speech_id: "a",
        pcm_f32_base64: Buffer.alloc(1920 * 4).toString("base64"),
        samples: 1920,
        sample_rate: 24000,
        audio_samples_end: 1920 * n,
    });
}
frame(0, 1);
frame(0.27, 2); // 10 ms of queued audio is enough for a seamless join.
frame(0.28, 2); // Duplicate.
frame(0.29, 3, 0); // Stale epoch.
frame(0.40, 3); // Real underflow. Restore the startup cushion.
assert.deepEqual(starts.map((s) => Math.round(s * 1000)), [200, 280, 600]);
console.log("PLAYBACK_TIMELINE_PASS");
