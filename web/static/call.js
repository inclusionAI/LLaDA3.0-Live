import { initLanguage, tr } from "./i18n.js?v=1";

const BASE = new URL(".", location.href);
const api = (path) => new URL(path, BASE).href;
const $ = (id) => document.getElementById(id);
const labels = {
    silence: "倾听中",
    response: "正在回应",
    backchannel: "附和回应",
    listen: "重新倾听",
};
const taskLabels = {
    preview: "仅预览委派指令",
    waiting_backend: "等待后台",
    running: "处理中",
    pausing: "正在暂停",
    paused: "已暂停",
    resuming: "正在恢复",
    completed: "已完成",
    waiting_user: "需要补充",
    cancelling: "正在取消",
    cancelled: "已取消",
    failed: "失败",
    interrupted: "已中断",
};
function decisionLabel(state) {
    return tr(labels[state]) || state;
}

initLanguage(() => {
    buttons();
    listMicrophones().catch(() => {});
    configureRecording(S.recordingMode);
    renderCallState();
    if (S.lastDecision)
        $("decision").textContent = decisionLabel(S.lastDecision);
    $("muteLabel").textContent = S.muted ? tr("取消静音") : tr("静音");
    for (const task of S.tasks.values()) updateBackendPanel(task);
    if (S.tasks.size) renderTasks();
    if (!$("drawer").hidden)
        openDrawer(document.querySelector(".drawer-pane:not([hidden])").id);
    status();
});

const S = {
    ms: 400,
    active: false,
    busy: false,
    ending: false,
    ws: null,
    stream: null,
    cap: null,
    node: null,
    source: null,
    play: null,
    gain: null,
    nodes: new Set(),
    playAt: 0,
    epoch: 0,
    seq: 0,
    sent: new Map(),
    tasks: new Map(),
    records: [],
    urls: [],
    current: null,
    currentSpeech: null,
    voice: [],
    voiceSilent: 0,
    started: 0,
    muted: false,
    ready: false,
    mode: "mic",
    recordingMode: "off",
    sourceBlob: null,
    pendingAudio: [],
    playSegments: new Map(),
    audioReceived: new Map(),
    inputAnalyser: null,
    outputAnalyser: null,
    transcript: "",
    lastDecision: null,
    lastInputEnergy: 0,
};
const fmtTime = (n) =>
    `${String(Math.floor(n / 60)).padStart(2, "0")}:${String(Math.floor(n % 60)).padStart(2, "0")}`;
function notice(message) {
    $("notice").textContent = message;
    $("notice").hidden = !message;
}
function record(e) {
    if (e.type === "audio_packet") {
        const { pcm_f32_base64, ...meta } = e.packet;
        S.records.push({ at: Date.now(), type: e.type, packet: meta });
    } else S.records.push({ at: Date.now(), ...e });
}
function scroll() {
    const c = $("chat");
    c.scrollTop = c.scrollHeight;
}
function clearEmpty() {
    $("empty")?.remove();
}
function line(text) {
    $("eventLog").textContent +=
        new Date().toLocaleTimeString(document.documentElement.lang, {
            hour12: false,
        }) +
        " " +
        text +
        "\n";
}
function appendTranscript(text) {
    clearEmpty();
    if (!S.current && S.transcript) S.transcript += "\n\n";
    S.current = true;
    S.transcript += text;
    $("transcriptText").textContent = S.transcript;
    appendCaptions(text);
    scroll();
}
function renderCaptions() {
    const now = performance.now();
    S.captionLines = (S.captionLines || [])
        .filter((line) => now - line.at < 6000)
        .slice(-2);
    if (S.captionDraft && now - S.captionDraftAt >= 6000) S.captionDraft = "";
    const lines = [
        ...S.captionLines,
        ...(S.captionDraft
            ? [{ text: S.captionDraft, at: S.captionDraftAt }]
            : []),
    ].slice(-3);
    const nodes = lines.map((line) => {
        const node = document.createElement("span");
        node.className = "caption-line";
        node.textContent = line.text;
        node.style.animationDelay = -(now - line.at) + "ms";
        return node;
    });
    $("captionText").replaceChildren(...nodes);
}
function finishCaptions() {
    if (S.captionDraft?.trim()) {
        S.captionLines = [
            ...(S.captionLines || []),
            { text: S.captionDraft.trim(), at: performance.now() },
        ].slice(-2);
    }
    S.captionDraft = "";
    renderCaptions();
}
function appendCaptions(text) {
    S.captionDraft = S.captionDraft || "";
    for (const char of text) {
        S.captionDraft += char;
        S.captionDraftAt = performance.now();
        if (/[。！？!?；;\n]/u.test(char) || [...S.captionDraft].length >= 48)
            finishCaptions();
    }
    renderCaptions();
}
function configureRecording(mode) {
    S.recordingMode = ["local", "server"].includes(mode) ? mode : "off";
    const server = S.recordingMode === "server";
    const off = S.recordingMode === "off";
    $("recordingPolicy").textContent = off
        ? tr("通话录音已关闭")
        : server
          ? tr("通话将自动录音并上传，所有可访问此服务的人都能回听。")
          : tr("仅在本页录音，刷新前请下载。");
    $("callRecordingPanel").hidden = off;
    $("recordings").closest("details").hidden = off;
    for (const id of ["refreshHistory", "callHistoryStatus"])
        $(id).hidden = !server;
    if (!server) $("moreHistory").hidden = true;
    if (server && !S.historyLoaded) loadCallHistory();
}
function addRecording(blob, label) {
    if (S.recordingMode === "off") return;
    const row = document.createElement("div");
    row.className = "recording";
    const name = document.createElement("span");
    name.textContent =
        label +
        " · " +
        new Date().toLocaleTimeString(document.documentElement.lang, {
            hour12: false,
        });
    const audio = document.createElement("audio");
    audio.controls = true;
    audio.preload = "none";
    const url = URL.createObjectURL(blob);
    S.urls.push(url);
    audio.src = url;
    row.append(name, audio);
    $("recordings").append(row);
}
// Keep the Thinker's generated text separate from fading playback captions.
let thinkerTurn = null;
let thinkerBoundary = true;
function thinkerMode(raw) {
    $("thinkerDetail").setAttribute("aria-pressed", String(raw));
    $("thinkerReadable").setAttribute("aria-pressed", String(!raw));
    $("thinkerRaw").hidden = !raw;
    $("thinkerText").hidden = raw;
    const box = raw ? $("thinkerRaw") : $("thinkerText");
    box.scrollTop = box.scrollHeight;
}
$("thinkerReadable").onclick = () => thinkerMode(false);
$("thinkerDetail").onclick = () => thinkerMode(true);
function updateThinkerBox(box, render) {
    const follow = box.scrollHeight - box.scrollTop - box.clientHeight < 28;
    render();
    if (follow) box.scrollTop = box.scrollHeight;
}
function ensureThinkerTurn() {
    if (thinkerTurn) return thinkerTurn;
    const turn = document.createElement("div");
    turn.className = "thinker-turn";
    const speech = document.createElement("span");
    turn.append(speech);
    $("thinkerText").append(turn);
    thinkerTurn = { turn, speech };
    return thinkerTurn;
}
function thinkerChunk(e) {
    if (thinkerBoundary || e.state === "listen" || e.state === "silence")
        thinkerTurn = null;
    thinkerBoundary =
        e.turn_eos || !["response", "backchannel"].includes(e.state);
    if (e.raw) {
        const box = $("thinkerRaw");
        updateThinkerBox(box, () => {
            const row = document.createElement("div");
            const stamp = document.createElement("span");
            stamp.textContent = ((e.seq * S.ms) / 1000).toFixed(1) + "s";
            const value = document.createElement("code");
            value.textContent = e.raw;
            row.append(stamp, value);
            box.append(row);
            if (box.childElementCount > 1500) box.firstElementChild.remove();
        });
    }
    if (e.attributes?.length || e.delegations?.length) {
        updateThinkerBox($("thinkerText"), () => {
            const { turn, speech } = ensureThinkerTurn();
            for (const label of e.attributes || []) {
                const tag = document.createElement("span");
                tag.className = "thinker-label";
                tag.textContent = label;
                turn.insertBefore(tag, speech);
            }
            for (const goal of e.delegations || []) {
                const line = document.createElement("div");
                line.className = "thinker-task";
                line.textContent =
                    (S.delegationMode === "preview"
                        ? tr("委派指令 · ")
                        : tr("委派 · ")) + goal;
                turn.append(line);
                thinkerBoundary = true;
            }
        });
    }
}
function thinkerText(e) {
    if (!e.text) return;
    updateThinkerBox($("thinkerText"), () =>
        ensureThinkerTurn().speech.append(e.text),
    );
    if (e.turn_eos) thinkerBoundary = true;
}

function resetTranscript() {
    thinkerTurn = null;
    thinkerBoundary = true;
    $("thinkerText").replaceChildren();
    $("thinkerRaw").replaceChildren();
    S.transcript = "";
    S.current = null;
    S.captionLines = [];
    S.captionDraft = "";
    $("transcriptText").textContent = "";
    $("captionText").textContent = "";
    $("recordings").replaceChildren();
    $("eventLog").textContent = "";
}
function upsertCallRecording(item) {
    S.callArchive = S.callArchive || new Map();
    let entry = S.callArchive.get(item.id);
    if (!entry) {
        entry = { id: item.id };
        const row = document.createElement("div");
        row.className = "full-recording";
        const title = document.createElement("span"),
            audio = document.createElement("audio"),
            download = document.createElement("a"),
            state = document.createElement("small"),
            retry = document.createElement("button");
        audio.controls = true;
        audio.preload = "none";
        download.className = "recording-download";
        download.textContent = tr("下载完整录音");
        state.className = "recording-save-state";
        retry.className = "recording-retry";
        retry.textContent = tr("重试保存");
        retry.onclick = () => uploadCallRecording(entry);
        row.append(title, audio, download, state, retry);
        Object.assign(entry, { row, title, audio, download, state, retry });
        S.callArchive.set(item.id, entry);
        $("callRecordings").prepend(row);
    }
    Object.assign(entry, item);
    entry.title.textContent =
        new Date(entry.started_at * 1000).toLocaleString(
            document.documentElement.lang,
            {
                hour12: false,
            },
        ) +
        " · " +
        fmtTime(entry.duration_ms / 1000) +
        tr(" · 双方通话");
    if (!entry.audio.src)
        entry.audio.src = entry.saved
            ? api("api/recordings/" + entry.id + "/audio")
            : entry.localUrl;
    entry.download.href = entry.saved
        ? api("api/recordings/" + entry.id + "/audio?download=true")
        : entry.localUrl;
    entry.download.download = entry.filename;
    entry.state.textContent = entry.localOnly
        ? tr("仅本页保存")
        : entry.saved
          ? tr("已保存到服务端")
          : entry.uploading
            ? tr("正在上传到服务端…")
            : entry.error
              ? tr("服务端保存失败：") + entry.error
              : tr("等待上传");
    entry.retry.hidden =
        !!entry.localOnly || !!entry.saved || !!entry.uploading;
    entry.retry.disabled = !!entry.uploading;
    return entry;
}
async function uploadCallRecording(entry) {
    if (
        S.recordingMode !== "server" ||
        entry.localOnly ||
        entry.uploading ||
        entry.saved
    )
        return;
    entry.uploading = true;
    entry.error = null;
    upsertCallRecording(entry);
    try {
        const response = await fetch(api("api/recordings/" + entry.id), {
            method: "PUT",
            headers: {
                "Content-Type": entry.blob.type,
                "X-Recording-Started-Ms": String(
                    Math.round(entry.started_at * 1000),
                ),
                "X-Recording-Duration-Ms": String(entry.duration_ms),
            },
            body: entry.blob,
        });
        if (!response.ok) {
            let detail;
            try {
                detail = (await response.json()).detail;
            } catch {}
            throw new Error(
                typeof detail === "string" ? detail : "HTTP " + response.status,
            );
        }
        const saved = await response.json();
        if (!entry.saved) S.historyTotal = (S.historyTotal || 0) + 1;
        $("callHistoryStatus").textContent =
            tr("服务端已保存 ") + S.historyTotal + tr(" 次通话");
        upsertCallRecording({
            ...saved,
            saved: true,
            uploading: false,
            blob: null,
        });
        if (!S.active)
            $("recordingStatus").textContent = tr(
                "完整录音已保存到服务端，刷新后仍可回听、下载。",
            );
    } catch (error) {
        upsertCallRecording({
            id: entry.id,
            uploading: false,
            error: error.message,
        });
        if (!S.active)
            $("recordingStatus").textContent = tr(
                "录音尚未保存到服务端，请重试保存或先下载。",
            );
    }
}
async function loadCallHistory(more = false) {
    if (S.recordingMode !== "server" || S.loadingHistory) return;
    S.loadingHistory = true;
    $("refreshHistory").disabled = true;
    try {
        const offset = more ? S.historyNext || 0 : 0,
            response = await fetch(
                api("api/recordings?offset=" + offset + "&limit=50"),
            );
        if (response.status === 401) return;
        if (!response.ok) throw new Error("HTTP " + response.status);
        const data = await response.json();
        if (!more && S.callArchive) {
            for (const [id, entry] of S.callArchive)
                if (entry.saved) {
                    entry.row.remove();
                    S.callArchive.delete(id);
                }
        }
        for (const item of data.recordings)
            upsertCallRecording({ ...item, saved: true, uploading: false });
        for (const entry of [...(S.callArchive?.values() || [])].sort(
            (a, b) => b.started_at - a.started_at,
        ))
            $("callRecordings").append(entry.row);
        S.historyNext = data.next_offset;
        S.historyTotal = data.total;
        $("moreHistory").hidden = data.next_offset === null;
        $("callHistoryStatus").textContent = data.total
            ? tr("服务端已保存 ") + data.total + tr(" 次通话")
            : tr("尚无已保存的历史通话。");
        S.historyLoaded = true;
    } catch (error) {
        $("callHistoryStatus").textContent =
            tr("历史录音读取失败：") + error.message + tr("，可点击刷新重试。");
    } finally {
        S.loadingHistory = false;
        $("refreshHistory").disabled = false;
    }
}
function startCallRecording() {
    if (S.recordingMode === "off") return;
    try {
        if (!globalThis.MediaRecorder)
            throw new Error(tr("当前浏览器不支持完整通话录音。"));
        const destination = S.play.createMediaStreamDestination();
        S.source.connect(destination);
        S.gain.connect(destination);
        const mime = [
            "audio/webm;codecs=opus",
            "audio/mp4",
            "audio/ogg;codecs=opus",
        ].find((type) => MediaRecorder.isTypeSupported(type));
        let recorder;
        try {
            recorder = new MediaRecorder(destination.stream, {
                ...(mime ? { mimeType: mime } : {}),
                audioBitsPerSecond: 128000,
            });
        } catch (error) {
            S.source.disconnect(destination);
            S.gain.disconnect(destination);
            destination.stream.getTracks().forEach((t) => t.stop());
            throw error;
        }
        const r = {
            localOnly: S.recordingMode === "local",
            recorder,
            destination,
            source: S.source,
            output: S.gain,
            chunks: [],
            started: Date.now(),
            startedClock: performance.now(),
            session: S.session,
        };
        r.done = new Promise((resolve) => (r.resolve = resolve));
        S.callRecorder = r;
        const finalize = () => {
            if (r.finished) return;
            r.finished = true;
            try {
                r.source.disconnect(destination);
            } catch {}
            try {
                r.output.disconnect(destination);
            } catch {}
            destination.stream.getTracks().forEach((t) => t.stop());
            if (!r.error && r.chunks.length) {
                const type = recorder.mimeType || r.chunks[0].type,
                    blob = new Blob(r.chunks, { type }),
                    url = URL.createObjectURL(blob),
                    extension = type.includes("mp4")
                        ? "m4a"
                        : type.includes("ogg")
                          ? "ogg"
                          : "webm",
                    name =
                        "duplex-call-" +
                        new Date(r.started).toISOString().replaceAll(":", "-") +
                        "." +
                        extension;
                S.callRecordingUrls = S.callRecordingUrls || [];
                S.callRecordingUrls.push(url);
                const entry = upsertCallRecording({
                    id: r.session,
                    localOnly: r.localOnly,
                    started_at: r.started / 1000,
                    duration_ms: Math.max(
                        0,
                        Math.round(performance.now() - r.startedClock),
                    ),
                    filename: name,
                    blob,
                    localUrl: url,
                    saved: false,
                });
                $("recordingStatus").textContent = r.localOnly
                    ? tr("录音仅保留在本页，刷新前请下载。")
                    : tr("通话已结束，正在保存完整录音到服务端…");
                if (!r.localOnly) uploadCallRecording(entry);
            } else
                $("recordingStatus").textContent = r.error
                    ? tr("录音未保存：") + r.error
                    : tr("本次没有生成录音。");
            r.chunks = [];
            r.resolve();
        };
        recorder.ondataavailable = (e) => {
            if (e.data?.size) r.chunks.push(e.data);
        };
        recorder.onstop = finalize;
        recorder.onerror = (e) => {
            r.error = e.error?.message || tr("浏览器录音失败");
            if (recorder.state !== "inactive") recorder.stop();
            else finalize();
        };
        try {
            recorder.start(1000);
        } catch (error) {
            r.error = error.message;
            finalize();
            S.callRecorder = null;
            throw error;
        }
        $("callRecordingPanel").hidden = false;
        $("recordingStatus").textContent =
            tr("正在录制双方音频 · 挂断后可下载");
    } catch (error) {
        $("callRecordingPanel").hidden = false;
        $("recordingStatus").textContent = error.message;
    }
}
async function finishCallRecording() {
    const r = S.callRecorder;
    if (!r) return;
    if (r.recorder.state !== "inactive") r.recorder.stop();
    await r.done;
    if (S.callRecorder === r) S.callRecorder = null;
}
function inputSettings() {
    return {
        silence_gate: $("silenceGate").value === "on",
        silence_auto: $("silenceMode").value === "auto",
        silence_auto_min_db: Number($("autoFloor").value),
        silence_threshold_db: Number($("silenceThreshold").value),
    };
}
function renderSilenceThreshold() {
    const auto = $("silenceMode").value === "auto",
        db = auto
            ? S.effectiveInputSettings?.silence_auto &&
              S.effectiveInputSettings.silence_auto_min_db ===
                  Number($("autoFloor").value)
                ? S.effectiveInputSettings.effective_silence_threshold_db
                : Math.max(
                      Number($("silenceThreshold").value),
                      Number($("autoFloor").value),
                  )
            : Number($("silenceThreshold").value);
    $("silenceThresholdValue").textContent =
        (auto ? tr("自动 · ") : "") +
        Number(db).toFixed(auto ? 1 : 0) +
        " dBFS";
    $("silenceThreshold").disabled =
        S.busy || $("silenceGate").value === "off" || auto;
    $("autoFloorControl").hidden = !auto;
    $("autoFloor").disabled = S.busy || $("silenceGate").value === "off";
    $("autoFloorValue").textContent = $("autoFloor").value + " dBFS";
    $("silenceThreshold").hidden = auto;
    $("manualScale").hidden = auto;
    $("silenceMode").disabled = S.busy || $("silenceGate").value === "off";
    $("silenceGate").disabled = S.busy;
    $("resetSilenceThreshold").disabled = S.busy;
}
function setInputSettings(settings) {
    if (!settings) return;
    $("silenceGate").value = settings.silence_gate ? "on" : "off";
    $("silenceMode").value = settings.silence_auto ? "auto" : "manual";
    $("autoFloor").value = String(settings.silence_auto_min_db ?? -30);
    $("silenceThreshold").value = String(settings.silence_threshold_db);
    renderSilenceThreshold();
}
function changeInputSettings() {
    renderSilenceThreshold();
    if (S.active) send({ type: "input_settings", ...inputSettings() });
}
function microphoneOptions() {
    const enhanced = $("enhance").value === "on",
        device = $("microphone").value;
    return {
        channelCount: 1,
        echoCancellation: enhanced,
        noiseSuppression: enhanced,
        autoGainControl: enhanced,
        ...(device ? { deviceId: { exact: device } } : {}),
    };
}
async function listMicrophones() {
    if (!navigator.mediaDevices?.enumerateDevices) return;
    const previous = $("microphone").value,
        devices = await navigator.mediaDevices.enumerateDevices();
    $("microphone").replaceChildren();
    for (const [index, device] of [
        { deviceId: "", label: tr("系统默认麦克风") },
        ...devices.filter(
            (d) => d.kind === "audioinput" && d.deviceId !== "default",
        ),
    ].entries()) {
        const option = document.createElement("option");
        option.value = device.deviceId;
        option.textContent = device.label || tr("麦克风 ") + index;
        $("microphone").append(option);
    }
    if (
        [...$("microphone").querySelectorAll("option")].some(
            (o) => o.value === previous,
        )
    )
        $("microphone").value = previous;
    else $("microphone").value = "";
}
function showInputSettings(stream, context) {
    const actual = stream.getAudioTracks()[0]?.getSettings() || {},
        word = (v) =>
            v === true
                ? tr("已开启")
                : v === false
                  ? tr("已关闭")
                  : tr("浏览器未提供");
    $("actualAEC").textContent = word(actual.echoCancellation);
    $("actualAEC").dataset.state =
        actual.echoCancellation === true ? "on" : "unknown";
    $("actualProcessing").textContent =
        word(actual.noiseSuppression) + " / " + word(actual.autoGainControl);
    $("actualRates").textContent =
        (actual.sampleRate ? actual.sampleRate / 1000 + " kHz" : tr("未知")) +
        " / " +
        context.sampleRate / 1000 +
        " → 16 kHz";
    return {
        echoCancellation: actual.echoCancellation ?? null,
        noiseSuppression: actual.noiseSuppression ?? null,
        autoGainControl: actual.autoGainControl ?? null,
        sampleRate: actual.sampleRate ?? null,
        contextRate: context.sampleRate,
    };
}
function inputActivity(packet) {
    if (!S.active || S.muted || !playbackActive()) return;
    const threshold = Math.max(
            0.006,
            2 * (S.effectiveInputSettings?.rms_threshold || 0.001),
        ),
        now = performance.now();
    if (packet.rms >= threshold) {
        if (!S.voiceCandidate || now - S.voiceCandidate.last > 160)
            S.voiceCandidate = { at: now, last: now, frames: 0 };
        S.voiceCandidate.frames++;
        S.voiceCandidate.last = now;
    }
}
async function testEcho() {
    if (S.testing) {
        S.echoStop = true;
        return;
    }
    if (S.active || S.busy) return;
    S.testing = true;
    S.busy = true;
    S.echoStop = false;
    buttons();
    notice("");
    const results = [];
    let preview = [],
        testContext;
    try {
        if (!window.isSecureContext)
            throw new Error(tr("外放回声自检需要 HTTPS 和麦克风权限。"));
        testContext = new AudioContext({ latencyHint: "interactive" });
        await testContext.resume();
        const response = await fetch(api("api/sample"));
        if (!response.ok)
            throw new Error(tr("请先配置本地测试音频 DUPLEX_SAMPLE_AUDIO。"));
        const fixture = await response.arrayBuffer();
        for (const enhanced of [false, true]) {
            if (S.echoStop) break;
            let stream, context, node, source, voice;
            const packets = [];
            try {
                context = testContext;
                await context.resume();
                const options = {
                    ...microphoneOptions(),
                    echoCancellation: enhanced,
                    noiseSuppression: enhanced,
                    autoGainControl: enhanced,
                };
                stream = await navigator.mediaDevices.getUserMedia({
                    audio: options,
                    video: false,
                });
                await listMicrophones();
                const actual = showInputSettings(stream, context);
                await context.audioWorklet.addModule(
                    api("static/audio-worklet.js"),
                );
                node = new AudioWorkletNode(context, "duplex-capture", {
                    channelCount: 1,
                    channelCountMode: "explicit",
                    numberOfInputs: 1,
                    numberOfOutputs: 1,
                    outputChannelCount: [1],
                    processorOptions: { chunkSamples: 1280 },
                });
                node.port.onmessage = ({ data }) => {
                    if (data.samples)
                        packets.push({
                            samples: new Float32Array(data.samples),
                            end: data.end_time,
                        });
                };
                source = context.createMediaStreamSource(stream);
                source.connect(node);
                node.connect(context.destination);
                const buffer = await context.decodeAudioData(fixture.slice(0));
                voice = context.createBufferSource();
                voice.buffer = buffer;
                const gain = context.createGain();
                gain.gain.value = Number($("volume").value) / 100;
                voice.connect(gain);
                gain.connect(context.destination);
                const begin = context.currentTime,
                    start = begin + 1.2,
                    end = start + buffer.duration;
                voice.start(start);
                while (context.currentTime < end + 0.6 && !S.echoStop) {
                    $("echoReadout").textContent =
                        (enhanced
                            ? tr("第 2 轮 · 增强开启")
                            : tr("第 1 轮 · 增强关闭")) +
                        (context.currentTime < start
                            ? tr("：采集房间底噪，请保持安静。")
                            : tr("：正在外放测试语音，请保持安静。"));
                    await new Promise((resolve) => setTimeout(resolve, 100));
                }
                const db = (a, b) => {
                    let energy = 0,
                        count = 0;
                    for (const p of packets)
                        if (p.end >= a && p.end <= b)
                            for (const x of p.samples) {
                                energy += x * x;
                                count++;
                            }
                    return count
                        ? 20 *
                              Math.log10(
                                  Math.max(1e-6, Math.sqrt(energy / count)),
                              )
                        : null;
                };
                results.push({
                    requested: enhanced,
                    actual,
                    room_db: db(begin + 0.15, start - 0.15),
                    playback_mic_db: db(start + 0.35, end - 0.15),
                    output_gain: gain.gain.value,
                });
                if (enhanced) preview = packets.map((p) => p.samples);
            } finally {
                try {
                    voice?.stop();
                } catch {}
                source?.disconnect();
                node?.disconnect();
                stream?.getTracks().forEach((t) => t.stop());
            }
        }
        if (S.echoStop) {
            $("echoReadout").textContent = tr("回声自检已结束。");
            return;
        }
        const [off, on] = results;
        if (off.playback_mic_db === null || on.playback_mic_db === null)
            throw new Error(tr("未采集到足够音频，请检查麦克风后重试。"));
        const delta = off.playback_mic_db - on.playback_mic_db;
        S.echoResult = {
            at: new Date().toISOString(),
            passes: results,
            enhancement_reduction_db: delta,
            scope: "Physical speaker/microphone capture. Combined AEC/NS/AGC comparison, not isolated AEC ERLE or a model interruption test.",
        };
        record({ type: "echo_test", ...S.echoResult });
        $("echoReadout").textContent =
            tr("外放收音：增强关 ") +
            off.playback_mic_db.toFixed(1) +
            tr(" dBFS，增强开 ") +
            on.playback_mic_db.toFixed(1) +
            tr(" dBFS，降低 ") +
            delta.toFixed(1) +
            " dB。" +
            (on.actual.echoCancellation === true
                ? tr("AEC 实际已开启。")
                : tr("浏览器未确认 AEC 开启。")) +
            tr("此比较包含降噪与自动增益；请接通后再测试说话打断。");
        if (S.echoPreviewUrl) URL.revokeObjectURL(S.echoPreviewUrl);
        S.echoPreviewUrl = URL.createObjectURL(wav(preview));
        $("echoPreview").src = S.echoPreviewUrl;
        $("echoPreview").hidden = false;
        line(tr("外放回声自检完成 · 收音降低 ") + delta.toFixed(1) + " dB");
    } catch (error) {
        $("echoReadout").textContent = tr("回声自检未完成：") + error.message;
    } finally {
        await testContext?.close();
        S.testing = false;
        S.busy = false;
        buttons();
    }
}
let promptPresets = {};
const promptPicker = $("promptPreset");
const delegationPicker = $("delegationMode");
const promptBox = $("systemPrompt");
let initializedPrompt = false;
let customDraft = "";
function syncPreset() {
    const text = promptBox.value.trim();
    promptPicker.value = !text
        ? "custom"
        : Object.keys(promptPresets).find((k) => promptPresets[k] === text) ||
          "custom";
    if (promptPicker.value === "custom") customDraft = promptBox.value;
    updateExecutionOptions();
}
function usePromptDefault() {
    delegationPicker.value = "preview";
    promptBox.value = S.defaultPrompt?.text || "";
    syncPreset();
}
function initPromptChoices(presets) {
    if (!S.promptSupported) return;
    const fallback = S.defaultPrompt?.text || "";
    promptPresets = { ...presets, default: fallback };
    for (const option of promptPicker.options) {
        if (option.value !== "custom")
            option.hidden =
                !promptPresets[option.value] ||
                (option.value === "default" &&
                    Object.values(presets).includes(fallback));
    }
    if (initializedPrompt) return;
    initializedPrompt = true;
    if (!promptBox.value) promptBox.value = fallback;
    syncPreset();
}
function updateExecutionOptions() {
    const gui =
        promptPicker.value === "gui" ||
        (!promptBox.value.trim() &&
            !!promptPresets.gui &&
            S.defaultPrompt?.text === promptPresets.gui);
    delegationPicker.querySelector('[value="execute"]').disabled =
        gui || !S.delegation;
    if ((gui || !S.delegation) && delegationPicker.value === "execute")
        delegationPicker.value = "preview";
    refreshBackground();
}
promptPicker.onchange = () => {
    initializedPrompt = true;
    const k = promptPicker.value;
    promptBox.value = k === "custom" ? customDraft : promptPresets[k] || "";
    promptBox.scrollTop = 0;
    if (k === "custom") {
        $("promptEditor").open = true;
        promptBox.focus();
    }
    if (k === "gui") delegationPicker.value = "preview";
    updateExecutionOptions();
};
delegationPicker.onchange = refreshBackground;
promptBox.addEventListener("input", () => {
    initializedPrompt = true;
    syncPreset();
});
$("useDefaultSystemPrompt").onclick = usePromptDefault;
$("editDefaultSystemPrompt").onclick = () => {
    promptBox.value = S.defaultPrompt?.text || "";
    syncPreset();
    promptBox.focus();
};

function buttons() {
    $("startLabel").textContent = S.busy ? tr("连接中…") : tr("开始通话");
    for (const id of [
        "microphone",
        "enhance",
        "backend",
        "input",
        "file",
        "promptPreset",
        "delegationMode",
        "systemPrompt",
        "useDefaultSystemPrompt",
        "editDefaultSystemPrompt",
    ])
        $(id).disabled =
            S.active ||
            S.busy ||
            (id === "backend" &&
                (S.delegation === false ||
                    delegationPicker.value !== "execute")) ||
            ([
                "promptPreset",
                "systemPrompt",
                "useDefaultSystemPrompt",
                "editDefaultSystemPrompt",
            ].includes(id) &&
                S.promptSupported === false);
    $("start").hidden = S.active;
    $("start").disabled = S.busy || !S.ready;
    $("stop").hidden = !S.active;
    refreshBackground();
    $("mute").disabled = !S.active || S.mode !== "mic";
    $("interrupt").disabled = !S.active;
    renderSilenceThreshold();
    $("echoTest").disabled = S.active || (S.busy && !S.testing);
    $("echoTest").textContent = S.testing
        ? tr("结束回声自检")
        : tr("外放回声自检 · 约 12 秒");
    $("liveDot").className =
        "dot" + (S.active ? " live" : S.busy ? " busy" : "");
}
function cancelAudio(epoch = S.epoch, reason = null) {
    const playing = playbackActive(),
        candidate = S.voiceCandidate,
        now = performance.now();
    if (reason === "model_listen" && playing) {
        const ms =
            candidate?.frames >= 2 && now - candidate.last < 800
                ? now - candidate.at
                : null;
        $("bargeReadout").textContent =
            ms === null
                ? tr("模型已打断外放 · 无可靠能量起点")
                : tr("模型已打断外放 · 能量上升后约 ") + Math.round(ms) + " ms";
        record({
            type: "model_playback_cut",
            reason,
            epoch,
            candidate_to_cut_ms: ms,
            scheduled_nodes: S.nodes.size,
        });
    }
    S.voiceCandidate = null;
    S.epoch = Math.max(S.epoch, epoch);
    S.playSegments.clear();
    S.audioReceived.clear();
    for (const n of S.nodes) {
        try {
            n.stop();
        } catch {}
    }
    S.nodes.clear();
    S.pendingAudio = [];
    S.playAt = 0;
    $("buffer").textContent = "0.0 s";
}
function schedule(packet) {
    if (packet.epoch < S.epoch) return;
    if (packet.epoch > S.epoch) cancelAudio(packet.epoch);
    if (packet.type !== "audio") return;
    if (!S.play || S.play.state !== "running") {
        S.pendingAudio.push(packet);
        $("resume").hidden = false;
        notice(tr("播放已暂停，点击“恢复播放”继续。"));
        if (S.pendingAudio.length > 256) {
            notice(tr("音频暂停过久，对话已结束。"));
            stop();
        }
        return;
    }
    const received = S.audioReceived.get(packet.speech_id) || 0;
    if (packet.audio_samples_end <= received) {
        record({
            type: "audio_dropped",
            reason: "duplicate_or_out_of_order",
            speech_id: packet.speech_id,
            epoch: packet.epoch,
        });
        return;
    }
    S.audioReceived.set(packet.speech_id, packet.audio_samples_end);
    const raw = atob(packet.pcm_f32_base64);
    const bytes = new Uint8Array(raw.length);
    for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
    const data = new Float32Array(bytes.buffer);
    const b = S.play.createBuffer(1, data.length, packet.sample_rate);
    b.copyToChannel(data, 0);
    const n = S.play.createBufferSource();
    n.buffer = b;
    n.connect(S.gain);
    const now = S.play.currentTime;
    // Keep a contiguous timeline while audio is queued. Even a short
    // remaining tail can accept a scheduled AudioBufferSourceNode.
    const start = S.playAt > now ? S.playAt : now + 0.2;
    if (!received)
        record({
            type: "first_audio_scheduled",
            speech_id: packet.speech_id,
            source_audio_seq: packet.source_audio_seq,
            buffer_ms: (start - now) * 1000,
        });
    S.playAt = start + b.duration;
    S.nodes.add(n);
    S.playSegments.set(n, {
        start,
        end: S.playAt,
        speechId: packet.speech_id,
        epoch: packet.epoch,
        samples: data.length,
        samplesEnd: packet.audio_samples_end,
        rate: packet.sample_rate,
    });
    n.onended = () => {
        const seg = S.playSegments.get(n);
        if (seg && seg.epoch === S.epoch && !received)
            record({ type: "first_audio_ended", speech_id: seg.speechId });
        if (seg && seg.epoch === S.epoch)
            send({
                type: "playback",
                speech_id: seg.speechId,
                epoch: seg.epoch,
                played_samples: seg.samplesEnd,
            });
        S.nodes.delete(n);
        S.playSegments.delete(n);
    };
    n.start(start);
}
// Display only task fields already scoped to this call by the gateway.
const backendPanel = document.createElement("section");
backendPanel.className = "thinker-output backend-output";
backendPanel.hidden = true;
backendPanel.setAttribute("aria-label", tr("后台返回结果"));
const backendBar = document.createElement("div");
backendBar.className = "thinker-bar";
const backendTitle = document.createElement("strong");
backendTitle.textContent = tr("后台返回结果");
const backendMore = document.createElement("button");
backendMore.type = "button";
backendMore.onclick = () => openDrawer("tasksPane");
backendBar.append(backendTitle, backendMore);
const backendList = document.createElement("div");
backendList.className = "backend-list";
backendList.tabIndex = 0;
backendList.setAttribute("role", "log");
backendList.setAttribute("aria-label", tr("本次通话的后台任务与结果"));
backendPanel.append(backendBar, backendList);
document.querySelector(".call-dock").after(backendPanel);
const backendEntries = new Map();
function backendField(parent, cls, text) {
    const line = document.createElement("div");
    line.className = cls;
    line.textContent = text;
    parent.append(line);
}
function showBackendAnswer(card, t) {
    if (t.result) {
        backendField(
            card,
            "backend-label",
            t.status === "waiting_user" ? tr("需要补充") : tr("完整结果"),
        );
        backendField(card, "backend-value", t.result);
    }
    if (t.foreground_summary) {
        backendField(card, "backend-label", tr("口播摘要"));
        backendField(
            card,
            "backend-value backend-summary",
            t.foreground_summary,
        );
    }
}
function updateBackendPanel(t) {
    const prev = backendEntries.get(t.task_id);
    const card = prev || document.createElement("article");
    const follow = !prev || backendList.scrollTop < 12;
    const top = backendList.scrollTop;
    card.replaceChildren();
    card.className = "backend-entry";
    backendField(
        card,
        "backend-meta",
        [
            t.backend_model_used || t.backend_model,
            tr(taskLabels[t.status]) || t.status,
        ]
            .filter(Boolean)
            .join(" · "),
    );
    if (t.goal) backendField(card, "backend-goal", t.goal);
    if (t.result || t.foreground_summary) showBackendAnswer(card, t);
    else
        backendField(
            card,
            "backend-pending",
            t.message || tr(taskLabels[t.status]) || tr("等待后台返回…"),
        );
    if (!prev || t.result || t.foreground_summary) backendList.prepend(card);
    backendEntries.set(t.task_id, card);
    backendMore.textContent = tr("全部任务 (") + backendEntries.size + ") ›";
    backendPanel.hidden = false;
    backendList.scrollTop = follow ? 0 : top;
}
function clearBackendPanel() {
    backendEntries.clear();
    backendList.replaceChildren();
    backendPanel.hidden = true;
}

function updateTask(t) {
    const old = S.tasks.get(t.task_id);
    if (old && t.revision < old.revision) return;
    const merged = t.revision > old?.revision ? { ...t } : { ...old, ...t };
    if (["failed", "cancelled"].includes(merged.status)) {
        delete merged.foreground_summary;
        delete merged.result;
    }
    S.tasks.set(t.task_id, merged);
    updateBackendPanel(merged);
    if (!old)
        line(
            merged.status === "preview"
                ? tr("仅预览委派指令")
                : tr("任务已委派给 ") + merged.backend_model,
        );
    else if (old.status !== "completed" && t.status === "completed") {
        line(tr("后台结果已返回"));
        S.current = null;
    }
    renderTasks();
}
function renderTasks() {
    const root = $("tasks");
    root.replaceChildren();
    $("taskCount").textContent = S.tasks.size;
    for (const t of S.tasks.values()) {
        const card = document.createElement("div");
        card.className = "task";
        const head = document.createElement("div");
        head.className = "task-head";
        const model = document.createElement("span");
        model.className = "task-model";
        model.textContent = t.backend_model_used || t.backend_model || "";
        const status = document.createElement("span");
        status.className = "task-status " + t.status;
        status.textContent = tr(taskLabels[t.status]) || t.status;
        head.append(model, status);
        card.append(head);
        const goal = document.createElement("p");
        goal.textContent = t.goal || tr("后台任务");
        card.append(goal);
        const msg = document.createElement("p");
        msg.className = "task-message";
        msg.textContent = t.message || "";
        card.append(msg);
        showBackendAnswer(card, t);
        if (t.artifacts?.length) {
            const sources = document.createElement("div");
            sources.className = "task-sources";
            const title = document.createElement("strong");
            title.textContent = tr("资料来源");
            sources.append(title);
            for (const value of t.artifacts) {
                try {
                    const url = new URL(value);
                    if (!["https:", "http:"].includes(url.protocol)) continue;
                    const link = document.createElement("a");
                    link.href = url.href;
                    link.target = "_blank";
                    link.rel = "noopener noreferrer";
                    link.textContent = url.hostname + url.pathname;
                    sources.append(link);
                } catch {}
            }
            card.append(sources);
        }
        if (
            ![
                "completed",
                "cancelled",
                "failed",
                "waiting_user",
                "interrupted",
                "preview",
            ].includes(t.status)
        ) {
            const ctl = document.createElement("div");
            ctl.className = "task-controls";
            for (const [action, label] of [
                [
                    t.status === "paused" ? "resume" : "pause",
                    t.status === "paused" ? tr("恢复") : tr("暂停"),
                ],
                ["cancel", tr("取消")],
            ]) {
                const b = document.createElement("button");
                b.textContent = label;
                b.disabled = !S.active;
                b.onclick = () =>
                    send({ type: "task_control", task_id: t.task_id, action });
                ctl.append(b);
            }
            card.append(ctl);
        }
        root.append(card);
    }
    refreshBackground();
}
function receive(e) {
    record(e);
    switch (e.type) {
        case "ready":
            S.catchUp = S.mode === "mic" && e.catch_up === true;
            S.effectiveInputSettings = e.input_settings || null;
            setInputSettings(e.input_settings);
            S.effectiveSystemPrompt = e.system_prompt || null;
            S.delegationMode = e.delegation_mode || "preview";
            if (e.system_prompt)
                line(
                    tr("系统提示词 · ") +
                        (e.system_prompt.source === "custom"
                            ? tr("自定义")
                            : tr("模型默认")) +
                        " · " +
                        e.system_prompt.prefix_tokens +
                        " tokens",
                );
            break;
        case "input_settings":
            S.effectiveInputSettings = e.settings;
            setInputSettings(e.settings);
            line(
                tr("底噪处理已更新 · ") +
                    (e.settings.silence_gate
                        ? e.settings.silence_auto
                            ? tr("自动调整")
                            : e.settings.silence_threshold_db + " dBFS"
                        : tr("保留原始输入")),
            );
            break;
        case "accepted":
            if (e.input_settings) {
                S.effectiveInputSettings = e.input_settings;
                renderSilenceThreshold();
            }
            $("noiseReadout").textContent =
                tr("输入 ") +
                (
                    e.input_rms_db ??
                    20 * Math.log10(Math.max(e.input_rms || 0, 1e-6))
                ).toFixed(1) +
                " dBFS · " +
                (e.silence_gated ? tr("本块已归零") : tr("本块保留")) +
                (e.input_settings?.silence_gate
                    ? tr(" · 生效阈值 ") +
                      (e.input_settings.effective_silence_threshold_db ??
                          e.input_settings.silence_threshold_db) +
                      " dBFS" +
                      (e.input_settings.silence_auto
                          ? e.input_settings.silence_calibrating
                              ? tr(" · 正在估计底噪")
                              : e.input_settings.noise_floor_db == null
                                ? tr(" · 等待平稳底噪")
                                : tr(" · 底噪 ") +
                                  e.input_settings.noise_floor_db +
                                  " dBFS"
                          : "")
                    : "");
            $("sourceLabel").textContent = S.muted
                ? tr("发送静音，继续接收回复")
                : S.mode === "mic"
                  ? e.silence_gated
                      ? tr("麦克风 · 低电平静音已归零")
                      : tr("麦克风 · 输入电平 ") + (e.input_rms || 0).toFixed(3)
                  : tr("录音回放中");
            break;
        case "input_skipped":
            S.sent.delete(e.seq);
            break;
        case "chunk": {
            thinkerChunk(e);
            const start = S.sent.get(e.seq);
            $("latency").textContent =
                Math.round(start ? performance.now() - start : e.latency_ms) +
                " ms";
            S.sent.delete(e.seq);
            $("decision").textContent = decisionLabel(e.state);
            S.lastDecision = e.state;
            if (!["response", "backchannel"].includes(e.state)) {
                S.current = null;
                finishCaptions();
            }
            break;
        }
        case "text":
            thinkerText(e);
            appendTranscript(e.text);
            if (e.turn_eos) finishCaptions();
            break;
        case "speech_started":
            S.currentSpeech = e.speech_id;
            break;
        case "speech_finished":
            if (e.speech_id === S.currentSpeech) S.current = null;
            break;
        case "cancel_audio":
            if (e.epoch > S.epoch) cancelAudio(e.epoch, e.reason);
            break;
        case "audio_packet":
            schedule(e.packet);
            break;
        case "task":
            updateTask(e.task);
            break;
        case "notice":
            notice(e.message);
            break;
        case "error":
            notice(tr(e.message));
            stop();
            break;
    }
}
function send(e) {
    if (S.ws?.readyState === WebSocket.OPEN) S.ws.send(JSON.stringify(e));
}
function wav(chunks) {
    const length = chunks.reduce((n, a) => n + a.length, 0),
        a = new ArrayBuffer(44 + length * 2),
        v = new DataView(a);
    const str = (p, s) => {
        for (let i = 0; i < s.length; i++) v.setUint8(p + i, s.charCodeAt(i));
    };
    str(0, "RIFF");
    v.setUint32(4, 36 + length * 2, true);
    str(8, "WAVEfmt ");
    v.setUint32(16, 16, true);
    v.setUint16(20, 1, true);
    v.setUint16(22, 1, true);
    v.setUint32(24, 16000, true);
    v.setUint32(28, 32000, true);
    v.setUint16(32, 2, true);
    v.setUint16(34, 16, true);
    str(36, "data");
    v.setUint32(40, length * 2, true);
    let p = 44;
    for (const chunk of chunks)
        for (const x of chunk) {
            v.setInt16(
                p,
                Math.round(Math.max(-1, Math.min(1, x)) * 32767),
                true,
            );
            p += 2;
        }
    return new Blob([a], { type: "audio/wav" });
}
function finishVoice() {
    if (!S.voice.length) return;
    addRecording(wav(S.voice), tr("麦克风片段"));
    S.voice = [];
    S.voiceSilent = 0;
}
function captured(packet) {
    if (!S.active || S.ending) return;
    const data = new Float32Array(packet.samples);
    $("level").value = packet.rms;
    if (S.mode === "mic" && S.recordingMode !== "off") {
        if (packet.rms > 0.012) {
            S.voice.push(data.slice());
            S.voiceSilent = 0;
        } else if (S.voice.length) {
            S.voice.push(data.slice());
            S.voiceSilent += S.ms;
            if (S.voiceSilent >= 800) finishVoice();
        }
    }
    if (S.ws?.readyState !== WebSocket.OPEN) return;
    // Bound the outstanding window below the native queue's 32 slots.
    // Audio already submitted to WebSocket cannot be taken back.
    const pending = S.ws.bufferedAmount / data.byteLength;
    if (S.catchUp ? S.sent.size >= 24 || pending >= 24 : pending > 5) {
        notice(tr("网络发送积压，对话已停止。请检查连接后重新开始。"));
        stop();
        return;
    }
    const age = Math.max(0, (S.cap.currentTime - packet.end_time) * 1000 || 0);
    const behind = pending >= 1 || S.sent.size >= 2 || age >= S.ms;
    // Never infer speech from block RMS alone. Even the loudest sample
    // must be below the minimum selectable gate (-72 dBFS).
    const compact =
        S.catchUp &&
        (packet.rms === 0 ||
            (behind &&
                S.effectiveInputSettings?.silence_gate &&
                data.every((x) => Math.abs(x) < 0.00025)));
    if (behind)
        record({
            type: "input_backlog",
            seq: S.seq,
            age_ms: Math.round(age),
            pending_bytes: S.ws.bufferedAmount,
            outstanding: S.sent.size,
            compact,
        });
    S.sent.set(S.seq, performance.now() - age);
    S.ws.send(compact ? new Uint8Array(1).buffer : data.buffer);
    S.seq++;
    $("chunks").textContent = S.seq;
}
async function start() {
    if (S.busy || S.active || S.ending) return;
    S.busy = true;
    S.ending = false;
    notice("");
    buttons();
    try {
        if (!window.isSecureContext)
            throw new Error(
                tr("麦克风与音频处理需要 HTTPS，请使用提供的 HTTPS 地址。"),
            );
        S.mode = $("input").value;
        S.backend = $("backend").value;
        S.requestedSystemPrompt = $("systemPrompt").value.trim();
        S.delegationMode = delegationPicker.value;
        if (S.requestedSystemPrompt === S.defaultPrompt?.text)
            S.requestedSystemPrompt = "";
        S.effectiveSystemPrompt = null;
        S.effectiveInputSettings = null;
        S.voiceCandidate = null;
        S.inputActual = null;
        $("bargeReadout").textContent = tr("等待语音打断");
        cancelAudio();
        S.seq = 0;
        S.epoch = 0;
        S.sent.clear();
        S.tasks.clear();
        clearBackendPanel();
        S.records = [];
        S.current = null;
        S.voice = [];
        S.voiceSilent = 0;
        S.muted = false;
        for (const u of S.urls) URL.revokeObjectURL(u);
        S.urls = [];
        resetTranscript();
        $("tasks").replaceChildren();
        $("taskCount").textContent = "0";
        $("chunks").textContent = "0";
        $("latency").textContent = "—";
        $("muteLabel").textContent = tr("静音");
        $("mute").setAttribute("aria-pressed", "false");
        if (!S.play || S.play.state === "closed") {
            S.play = new AudioContext({ latencyHint: "interactive" });
            S.gain = S.play.createGain();
            S.outputAnalyser = S.play.createAnalyser();
            S.outputAnalyser.fftSize = 512;
            S.gain.connect(S.outputAnalyser);
            S.outputAnalyser.connect(S.play.destination);
        }
        S.gain.gain.value = Number($("volume").value) / 100;
        await S.play.resume();
        S.cap = S.play;
        await S.cap.resume();
        await S.cap.audioWorklet.addModule(api("static/audio-worklet.js"));
        let decoded = null;
        if (S.mode === "mic") {
            if (!navigator.mediaDevices?.getUserMedia)
                throw new Error(
                    tr("浏览器无法访问麦克风，请确认 HTTPS 和麦克风权限。"),
                );
            S.stream = await navigator.mediaDevices.getUserMedia({
                audio: microphoneOptions(),
                video: false,
            });
            S.inputActual = showInputSettings(S.stream, S.cap);
            await listMicrophones();
            if (
                $("enhance").value === "on" &&
                S.inputActual.echoCancellation !== true
            )
                notice(
                    tr("浏览器未确认回声消除开启，请查看左侧实际收音状态。"),
                );
            S.source = S.cap.createMediaStreamSource(S.stream);
        } else {
            $("actualAEC").textContent = tr("录音输入 · 不适用");
            $("actualProcessing").textContent = "—";
            $("actualRates").textContent =
                S.cap.sampleRate / 1000 + " → 16 kHz";
            let blob;
            if (S.mode === "sample") {
                const r = await fetch(api("api/sample"));
                if (!r.ok) throw new Error(tr("示例录音读取失败。"));
                blob = await r.blob();
            } else {
                blob = $("file").files[0];
                if (!blob) throw new Error(tr("请先选择一个音频文件。"));
                if (blob.size > 50 * 1024 * 1024)
                    throw new Error(tr("请选择小于50 MB的录音。"));
            }
            S.sourceBlob = S.recordingMode === "off" ? null : blob;
            decoded = await S.cap.decodeAudioData(await blob.arrayBuffer());
            S.source = S.cap.createBufferSource();
            S.source.buffer = decoded;
        }
        S.node = new AudioWorkletNode(S.cap, "duplex-capture", {
            channelCount: 1,
            channelCountMode: "explicit",
            numberOfInputs: 1,
            numberOfOutputs: 1,
            outputChannelCount: [1],
            processorOptions: { chunkSamples: S.ms * 16 },
        });
        S.node.port.onmessage = (e) => {
            if (e.data.type === "level") inputActivity(e.data);
            else captured(e.data);
        };
        S.node.onprocessorerror = () => {
            notice(tr("音频处理器停止，请重新开始。"));
            stop();
        };
        const ws = new WebSocket(
            api("api/conversation").replace(/^http/, "ws"),
        );
        S.ws = ws;
        await new Promise((resolve, reject) => {
            const timer = setTimeout(
                () => reject(new Error(tr("连接推理服务超时。"))),
                20000,
            );
            ws.onopen = () => {
                if (S.ws !== ws || S.ending) return;
                ws.send(
                    JSON.stringify({
                        type: "start",
                        chunk_ms: S.ms,
                        backend_model: S.backend,
                        system_prompt: S.requestedSystemPrompt || null,
                        delegation_mode: S.delegationMode,
                        ...inputSettings(),
                        input_mode: S.mode,
                        catch_up: S.mode === "mic",
                        capture_rate: S.cap.sampleRate,
                        input_processing:
                            S.mode === "mic" ? S.inputActual : null,
                        device_rate: S.stream
                            ?.getAudioTracks()[0]
                            ?.getSettings().sampleRate,
                    }),
                );
            };
            ws.onmessage = (event) => {
                if (S.ws !== ws || S.ending) return;
                try {
                    const e = JSON.parse(event.data);
                    if (e.type === "ready") {
                        clearTimeout(timer);
                        S.session = e.session_id;
                        configureRecording(e.recording_mode);
                        resolve();
                    }
                    if (e.type === "error" && !S.active) {
                        clearTimeout(timer);
                        reject(new Error(tr(e.message)));
                    }
                    receive(e);
                } catch (error) {
                    clearTimeout(timer);
                    reject(error);
                    notice(error.message);
                }
            };
            ws.onerror = () => {
                if (S.ws !== ws || S.ending) return;
                clearTimeout(timer);
                reject(new Error(tr("连接失败，请检查端口与 HTTPS 证书。")));
            };
            ws.onclose = () => {
                if (S.ws !== ws || S.ending) return;
                clearTimeout(timer);
                if (!S.active) reject(new Error(tr("连接已关闭。")));
                if (S.ws === ws && !S.ending) {
                    notice(tr("连接已断开，请重新开始对话。"));
                    stop();
                }
            };
        });
        startCallRecording();
        S.active = true;
        S.started = Date.now();
        S.lastDecision = null;
        S.inputAnalyser = S.cap.createAnalyser();
        S.inputAnalyser.fftSize = 512;
        S.source.connect(S.inputAnalyser);
        S.inputAnalyser.connect(S.node);
        S.node.connect(S.cap.destination);
        $("sourceLabel").textContent =
            S.mode === "mic"
                ? tr("麦克风正在发送")
                : S.mode === "sample"
                  ? tr("本地示例音频回放")
                  : tr("上传录音回放");
        $("stateLabel").textContent = tr("倾听中");
        if (S.backend) line(tr("新会话 · 后台 ") + S.backend);
        if (decoded) {
            addRecording(
                S.sourceBlob,
                (S.mode === "sample" ? tr("示例录音") : tr("上传录音")) +
                    " · " +
                    decoded.duration.toFixed(1) +
                    tr(" 秒"),
            );
            S.source.onended = () => {
                if (S.active) {
                    $("sourceLabel").textContent = tr("录音结束，继续等待回复");
                    line(tr("录音回放结束，继续发送静音以接收后台结果。"));
                }
            };
            S.source.start();
        }
    } catch (error) {
        notice(
            error.name === "NotAllowedError"
                ? tr("麦克风权限未开启，请在浏览器中允许后重试。")
                : error.message,
        );
        await stop();
    } finally {
        S.busy = false;
        buttons();
    }
}
async function stop() {
    if (S.ending) return;
    S.ending = true;
    S.active = false;
    const ws = S.ws;
    S.ws = null;
    if (ws) {
        ws.onmessage = null;
        ws.onopen = null;
        ws.onclose = null;
        ws.onerror = null;
    }
    if (ws?.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ type: "stop" }));
        ws.close(1000);
    } else if (ws?.readyState === WebSocket.CONNECTING) ws.close();
    finishVoice();
    cancelAudio();
    await finishCallRecording();
    if (S.node) {
        S.node.port.onmessage = null;
        S.node.disconnect();
        S.node = null;
    }
    if (S.stream) {
        for (const t of S.stream.getTracks()) t.stop();
        S.stream = null;
    }
    if (S.source) {
        try {
            S.source.disconnect();
        } catch {}
        S.source = null;
    }
    if (S.cap) {
        if (S.cap !== S.play) await S.cap.close().catch(() => {});
        S.cap = null;
    }
    S.inputAnalyser = null;
    S.lastInputEnergy = 0;
    S.sent.clear();
    $("level").value = 0;
    $("stateLabel").textContent = tr("通话已结束");
    $("sourceLabel").textContent = tr("麦克风未启用");
    $("decision").textContent = "—";
    $("resume").hidden = true;
    S.ending = false;
    buttons();
    renderTasks();
}
async function status() {
    try {
        const r = await fetch(api("api/status"));
        if (!r.ok) throw new Error(tr("状态读取失败"));
        const h = await r.json();
        S.ready = h.ready && h.chunk_ms.includes(400);
        $("echoTest").hidden = !h.sample_available;
        if (
            !S.backendConfigured &&
            h.backend_models.includes(h.default_model)
        ) {
            $("backend").replaceChildren(
                ...h.backend_models.map((name) => new Option(name, name)),
            );
            $("backend").value = h.default_model;
            S.backendConfigured = true;
            refreshBackground();
        }
        if (!S.active && !S.busy) configureRecording(h.recording_mode);
        S.promptSupported = !!h.supports_custom_system_prompt;
        S.defaultPrompt = h.default_system_prompt || null;
        S.delegation = !!(h.automatic_delegation && h.worker_ready);
        initPromptChoices(h.system_prompt_presets || {});
        $("defaultSystemPrompt").textContent =
            S.defaultPrompt?.text || tr("当前前台未提供默认提示词。");
        $("systemPromptHint").textContent = S.promptSupported
            ? tr(
                  "建议在双工预设上追加要求，过短的提示词可能导致模型无法正常回复。留空使用服务端默认，仅对新通话生效。",
              )
            : tr("当前前台暂不支持自定义系统提示词。");
        if (!S.active && !S.busy) updateExecutionOptions();
        if (h.frontend) $("frontendModel").textContent = h.frontend;
        $("input").querySelector('[value="sample"]').disabled =
            !h.sample_available;
        $("backendOptions").hidden = !S.delegation;
        if (h.silence_threshold_range_db) {
            for (const id of ["autoFloor", "silenceThreshold"]) {
                $(id).min = String(h.silence_threshold_range_db[0]);
                $(id).max = String(h.silence_threshold_range_db[1]);
            }
        }
        S.defaultInputSettings = h.input_settings_default || {
            silence_gate: true,
            silence_auto: true,
            silence_auto_min_db: -30,
            silence_threshold_db: -60,
        };
        if (!S.frontendConfigured && h.silence_gate_default !== undefined) {
            setInputSettings(S.defaultInputSettings);
            S.frontendConfigured = true;
        }
        $("service").textContent = S.ready ? tr("可接通") : tr("准备中");
        $("service").className = "service-pill" + (S.ready ? " online" : "");
        $("worker").textContent =
            h.automatic_delegation === false
                ? tr("后台执行已关闭，可预览委派")
                : h.worker_ready
                  ? tr("已连接 · 会话内可选模型")
                  : tr("后台未连接");
        buttons();
    } catch {
        $("service").textContent = tr("服务连接失败");
        S.ready = false;
        buttons();
    }
}
$("resume").onclick = async () => {
    try {
        await S.play?.resume();
        await S.cap?.resume();
        const queued = S.pendingAudio;
        S.pendingAudio = [];
        $("resume").hidden = true;
        notice("");
        for (const packet of queued) schedule(packet);
    } catch (error) {
        notice(error.message);
    }
};
$("start").onclick = start;
$("stop").onclick = stop;
$("interrupt").onclick = () => {
    cancelAudio(S.epoch + 1);
    send({ type: "interrupt" });
    line(tr("已请求打断当前发声。"));
};
$("mute").onclick = () => {
    S.muted = !S.muted;
    for (const t of S.stream?.getAudioTracks() || []) t.enabled = !S.muted;
    $("muteLabel").textContent = S.muted ? tr("取消静音") : tr("静音");
    $("mute").setAttribute("aria-pressed", String(S.muted));
    $("mute").setAttribute(
        "aria-label",
        S.muted ? tr("开启麦克风") : tr("静音麦克风"),
    );
    $("sourceLabel").textContent = S.muted
        ? tr("发送静音，继续接收回复")
        : tr("麦克风正在发送");
};
$("volume").oninput = () => {
    const n = Number($("volume").value);
    $("volumeLabel").textContent = n + "%";
    if (S.gain) S.gain.gain.value = n / 100;
};
$("backend").onchange = () => {
    S.backendConfigured = true;
    refreshBackground();
};
$("input").onchange = () => {
    $("fileLabel").hidden = $("input").value !== "file";
};
$("autoFloor").oninput = renderSilenceThreshold;
$("autoFloor").onchange = changeInputSettings;
$("silenceThreshold").oninput = renderSilenceThreshold;
$("silenceThreshold").onchange = changeInputSettings;
$("silenceGate").onchange = changeInputSettings;
$("silenceMode").onchange = changeInputSettings;
$("resetSilenceThreshold").onclick = () => {
    setInputSettings(
        S.defaultInputSettings || {
            silence_gate: true,
            silence_auto: true,
            silence_auto_min_db: -30,
            silence_threshold_db: -60,
        },
    );
    changeInputSettings();
};
$("export").onclick = () => {
    const data = {
        started_at: S.started,
        session_id: S.session,
        system_prompt: S.effectiveSystemPrompt,
        delegation_mode: S.delegationMode,
        input_settings: S.effectiveInputSettings,
        input_processing: S.inputActual,
        echo_test: S.echoResult,
        backend_model: S.backend,
        chunk_ms: S.ms,
        events: S.records,
        tasks: [...S.tasks.values()],
        user_audio_transcript: false,
    };
    const url = URL.createObjectURL(
        new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }),
    );
    const a = document.createElement("a");
    a.href = url;
    a.download =
        "duplex-conversation-" +
        new Date().toISOString().replaceAll(":", "-") +
        ".json";
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
};
setInterval(() => {
    if (S.active && S.play?.state === "running") {
        const now = S.play.currentTime;
        for (const seg of S.playSegments.values()) {
            if (seg.epoch !== S.epoch || now < seg.start) continue;
            const played = Math.min(
                seg.samples,
                Math.max(0, Math.floor((now - seg.start) * seg.rate)),
            );
            send({
                type: "playback",
                speech_id: seg.speechId,
                epoch: seg.epoch,
                played_samples: seg.samplesEnd - seg.samples + played,
            });
        }
    }
}, 100);
setInterval(() => {
    renderCaptions();
    if (S.active) {
        $("clock").textContent = fmtTime((Date.now() - S.started) / 1000);
        $("buffer").textContent =
            Math.max(0, S.playAt - (S.play?.currentTime || 0)).toFixed(1) +
            " s";
    }
}, 250);
setInterval(() => {
    if (S.active) send({ type: "ping" });
    else status();
}, 5000);
window.addEventListener("beforeunload", () => {
    S.ws?.close();
    for (const t of S.stream?.getTracks() || []) t.stop();
});
status();
function refreshBackground() {
    const running = [...S.tasks.values()].filter(
        (t) =>
            ![
                "completed",
                "cancelled",
                "failed",
                "waiting_user",
                "interrupted",
                "preview",
            ].includes(t.status),
    );
    const mode = S.active || S.busy ? S.delegationMode : delegationPicker.value;
    const preview = mode !== "execute";
    $("backend").disabled =
        preview || S.active || S.busy || S.delegation === false;
    $("backgroundSummary").textContent =
        mode === "disabled"
            ? tr("委派已关闭")
            : preview
              ? tr("仅预览委派指令，不调用后台")
              : running.length
                ? tr("后台任务进行中") + " · " + running.length
                : tr("后台 · ") + (S.active ? S.backend : $("backend").value);
    $("backgroundSummary").parentElement.classList.toggle(
        "working",
        running.length > 0,
    );
    $("taskBadge").hidden = running.length === 0;
}
function openDrawer(pane) {
    $("drawer").hidden = false;
    document.body.classList.add("drawer-open");
    for (const el of document.querySelectorAll(".drawer-pane"))
        el.hidden = el.id !== pane;
    for (const b of document.querySelectorAll("[data-pane]")) {
        const selected = b.dataset.pane === pane;
        b.classList.toggle("selected", selected);
        b.setAttribute("aria-selected", String(selected));
    }
    $("drawerTitle").textContent = {
        settingsPane: tr("通话设置"),
        tasksPane: tr("后台任务"),
        transcriptPane: tr("文字记录"),
    }[pane];
}
function closeDrawer() {
    $("drawer").hidden = true;
    document.body.classList.remove("drawer-open");
}
$("openSettings").onclick = () =>
    $("settingsPane").scrollIntoView({ behavior: "smooth", block: "start" });
$("openDetails").onclick = () =>
    openDrawer(S.tasks.size ? "tasksPane" : "transcriptPane");
$("closeDrawer").onclick = closeDrawer;
for (const b of document.querySelectorAll("[data-pane]"))
    b.onclick = () => openDrawer(b.dataset.pane);
document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeDrawer();
});
$("toggleCaptions").onclick = () => {
    const on = $("toggleCaptions").getAttribute("aria-pressed") !== "true";
    $("toggleCaptions").setAttribute("aria-pressed", String(on));
    $("caption").hidden = !on;
};
function playbackActive() {
    if (!S.active || S.play?.state !== "running") return false;
    const now = S.play.currentTime;
    for (const segment of S.playSegments.values())
        if (segment.start <= now && segment.end > now) return true;
    return false;
}
function renderCallState(inputEnergy = 0, outputEnergy = 0) {
    let title,
        hint,
        mode = "idle";
    const playing = playbackActive();
    const talking = S.active && !S.muted && inputEnergy > 0.008;
    const silentOutput = S.gain?.gain.value === 0;
    if (S.busy && !S.active) {
        title = tr("正在连接");
        hint = tr("等待音频权限与通话接通。");
    } else if (!S.active) {
        title = S.started ? tr("通话已结束") : tr("准备好就开始");
        hint = S.started
            ? tr("可以随时开启新的通话。")
            : tr("接通后，直接开口说话。");
    } else if (playing) {
        mode = silentOutput ? "muted" : "speaking";
        title = silentOutput
            ? tr("回复已静音")
            : talking
              ? tr("正在通话")
              : tr("正在发声");
        hint = silentOutput
            ? tr("回复仍按播放时间推进。")
            : talking
              ? tr("你的声音与回复同时传输。")
              : S.muted
                ? tr("麦克风已静音，仍在接收回复。")
                : tr("麦克风保持开启。");
    } else if (S.muted) {
        mode = "muted";
        title = tr("麦克风已静音");
        hint = tr("仍可接收对方的回应。");
    } else if (talking) {
        mode = "listening";
        title = tr("正在聆听");
        hint =
            S.mode === "mic"
                ? tr("你的声音正在持续送入。")
                : tr("正在接收录音输入。");
    } else if (S.nodes.size && S.play?.state === "running") {
        title = tr("即将发声");
        hint = tr("回复音频已就绪。");
    } else {
        title = tr("正在聆听");
        hint =
            S.mode === "mic"
                ? tr("直接说话，无需按住按钮。")
                : tr("录音回放结束后，会继续接收回复。");
    }
    $("stateLabel").textContent = title;
    $("callHint").textContent = hint;
    $("voiceOrb").dataset.mode = mode;
    $("voiceOrb").style.setProperty(
        "--energy",
        String(Math.min(1, Math.max(inputEnergy, outputEnergy) * 5)),
    );
    $("micIndicator").classList.toggle("on", talking);
    $("speakerIndicator").classList.toggle("on", playing && !silentOutput);
    $("micLabel").textContent = !S.active
        ? tr("未开启")
        : S.mode !== "mic"
          ? tr("录音输入")
          : S.muted
            ? tr("已静音")
            : talking
              ? tr("有声音")
              : tr("已开启");
    $("playbackLabel").textContent = !S.active
        ? tr("未播放")
        : playing
          ? silentOutput
              ? tr("音量为零")
              : tr("正在播放")
          : S.nodes.size
            ? tr("待播放")
            : tr("安静");
}
const waveBuffers = new WeakMap();
function drawWave(canvas, analyser, color) {
    const dpr = Math.min(2, window.devicePixelRatio || 1),
        rect = canvas.getBoundingClientRect(),
        width = Math.round(rect.width * dpr),
        height = Math.round(rect.height * dpr);
    if (!width || !height) return 0;
    if (canvas.width !== width || canvas.height !== height) {
        canvas.width = width;
        canvas.height = height;
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return 0;
    let data = waveBuffers.get(canvas);
    const size = analyser?.fftSize || 512;
    if (!data || data.length !== size) {
        data = new Float32Array(size);
        waveBuffers.set(canvas, data);
    }
    if (analyser && S.active) analyser.getFloatTimeDomainData(data);
    else data.fill(0);
    let energy = 0;
    for (const v of data) energy += v * v;
    energy = Math.sqrt(energy / data.length);
    ctx.clearRect(0, 0, width, height);
    ctx.lineWidth = dpr;
    ctx.strokeStyle = color;
    ctx.beginPath();
    const samples = Math.min(180, width);
    for (let i = 0; i < samples; i++) {
        const x = (i / (samples - 1)) * width,
            value = data[Math.floor((i / (samples - 1)) * (data.length - 1))];
        const y =
            height / 2 -
            Math.max(-0.9, Math.min(0.9, value * 3.2)) * height * 0.42;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
    }
    ctx.stroke();
    return energy;
}
let lastVisual = 0;
function visualizeCall(now) {
    requestAnimationFrame(visualizeCall);
    if (now - lastVisual < 32) return;
    lastVisual = now;
    const input = drawWave($("inputWave"), S.inputAnalyser, "#86b3d6"),
        output = drawWave($("outputWave"), S.outputAnalyser, "#a7dbc5");
    const dominant = playbackActive() ? S.outputAnalyser : S.inputAnalyser;
    drawWave($("mainWave"), dominant, playbackActive() ? "#c3f0db" : "#c3ddf4");
    renderCallState(input, output);
}
requestAnimationFrame(visualizeCall);
renderCallState();
refreshBackground();

$("echoTest").onclick = testEcho;
listMicrophones().catch(() => {});
globalThis.navigator?.mediaDevices?.addEventListener?.("devicechange", () => {
    if (!S.active && !S.busy) listMicrophones().catch(() => {});
});

$("refreshHistory").onclick = () => loadCallHistory();
$("moreHistory").onclick = () => loadCallHistory(true);
