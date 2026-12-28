// Exercise actual recorder callbacks without microphone, network or browser access.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const source = fs.readFileSync(path.join(__dirname, "../static/call.js"), "utf8");
const elements = new Map();
const S = {
    play: {
        createMediaStreamDestination: () => ({
            stream: { getTracks: () => [] },
        }),
    },
    source: { connect() {}, disconnect() {} },
    gain: { connect() {}, disconnect() {} },
};
let history = 0,
    uploads = 0,
    started = 0,
    entry;
const context = vm.createContext({
    tr: (s) => s,
    S,
    performance,
    Blob,
    URL,
    $(id) {
        if (!elements.has(id))
            elements.set(id, {
                closest() {
                    return this;
                },
            });
        return elements.get(id);
    },
    MediaRecorder: class {
        static isTypeSupported() {
            return true;
        }
        start() {
            started++;
        }
    },
    upsertCallRecording(item) {
        entry = item;
        return item;
    },
    loadCallHistory() {
        history++;
    },
    uploadCallRecording() {
        uploads++;
    },
});
for (const name of ["configureRecording", "startCallRecording"]) {
    const block = source.match(
        new RegExp("^function " + name + "\\(.*?^\\}", "ms"),
    );
    vm.runInContext(block[0], context);
}
for (const mode of [undefined, "off", "invalid"]) {
    context.configureRecording(mode);
    context.startCallRecording();
    assert.equal(started, 0);
    assert.equal(history, 0);
    assert.equal(elements.get("callRecordingPanel").hidden, true);
}
for (const mode of ["local", "server"]) {
    context.configureRecording(mode);
    context.startCallRecording();
    const r = S.callRecorder.recorder;
    r.ondataavailable({ data: new Blob(["audio"], { type: "audio/webm" }) });
    r.onstop();
    r.onstop();
    assert.equal(entry.localOnly, mode === "local");
    assert.equal(history, Number(mode === "server"));
    assert.equal(uploads, Number(mode === "server"));
    URL.revokeObjectURL(entry.localUrl);
}
assert.equal(started, 2);
console.log("RECORDING_POLICY_PASS");
