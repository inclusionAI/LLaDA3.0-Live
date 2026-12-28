const english = {
    "未生成双工结束标记。请恢复提示词预设，在预设后追加自定义要求，再重新通话。":
        "Missing duplex end marker. Restore a prompt preset, append any custom instructions, then start a new call.",
    "已达到上下文上限，请重新通话。":
        "Context limit reached. Start a new call.",
    "推理服务连接失败。": "Could not connect to the inference service.",
    "服务暂时不可用。": "Service temporarily unavailable.",
    "Duplex · 语音通话": "Duplex · Voice call",
    语音通话: "Voice call",
    界面语言: "Interface language",
    跟随浏览器: "Auto",
    中文: "中文",
    检查服务中: "Checking service",
    文字与后台任务: "Transcript and tasks",
    通话设置: "Call settings",
    收音与回声: "Audio & echo",
    "通话中保持双向音频连续传输。":
        "Two-way audio stays on throughout the call.",
    音频来源: "Audio source",
    麦克风: "Microphone",
    本地示例音频: "Sample audio",
    上传音频: "Audio file",
    选择音频文件: "Choose a file",
    麦克风设备: "Input device",
    系统默认麦克风: "System default",
    浏览器音频增强: "Browser audio processing",
    "开启 · 回声消除 / 降噪 / 自动增益": "On · Echo, noise & gain control",
    "关闭 · 原始收音对照": "Off · Raw audio",
    "AEC 回声消除": "Echo cancellation",
    等待麦克风: "Waiting for mic",
    "降噪 / 自动增益": "Noise / gain control",
    "设备 / 通话采样率": "Device / call rate",
    "外放回声自检 · 约 12 秒": "Test speaker echo · ~12 s",
    "接通前测试。请使用外放并保持安静，将分别比较增强关闭、开启后的实际收音。":
        "Use speakers and stay quiet during both passes. The test compares mic levels with processing off and on.",
    低电平底噪处理: "Noise gate",
    静音归零: "Zero quiet frames",
    "保留原始底噪 · 对照": "Keep raw input",
    静音阈值模式: "Threshold mode",
    "自动 · 跟随环境底噪": "Auto · Track background noise",
    "手动 · 固定阈值": "Manual · Fixed threshold",
    自动阈值下限: "Auto threshold floor",
    "可调范围 -72 至 -6 dBFS，默认 -30。背景人声触发时向右调高；数值越接近 0，过滤越强。":
        "Range −72 to −6 dBFS, default −30. Raise the floor to suppress nearby voices.",
    静音阈值: "Silence threshold",
    "更低 · 保留轻声": "Keep quiet voices",
    "更高 · 过滤底噪": "Filter noise",
    "接通后显示实际输入电平和归零结果。":
        "Input levels and gate activity appear during the call.",
    恢复自动模式: "Reset to auto",
    "自动模式持续估计底噪，约 2 秒后开始调整；默认 -30 至 -28 dBFS，调高下限时自动上限一起上移，最高 -6 dBFS。调高下限立即生效，无需等底噪估计。嘈杂人声可先试 -24 / -20 dBFS；请看输入电平与归零状态，若正常说话也被归零则调低。静音块仍持续发送。":
        "Noise estimation takes about two seconds. The default range is −30 to −28 dBFS. Raising the floor shifts the range immediately, up to −6 dBFS. For background voices, try −24 or −20. Lower it if the gate cuts your voice. Silent frames are still sent.",
    实时语音助手: "Live voice assistant",
    准备好就开始: "Ready when you are",
    "接通后，直接开口说话。": "Start a call and speak naturally.",
    你的声音: "You",
    麦克风未开启: "Mic off",
    麦克风输入波形: "Microphone waveform",
    对方发声: "Assistant",
    尚未接通: "Offline",
    实际播放音频波形: "Playback waveform",
    "Thinker 输出": "Thinker output",
    显示方式: "Display mode",
    正文: "Text",
    原始分块: "Raw chunks",
    模型回复和委派: "Responses and tasks",
    "通话中，模型的回复会在这里逐字显示。":
        "Responses will appear here as they are generated.",
    按时间排列的模型输出: "Model output in time order",
    "等待第一个音频块…": "Waiting for audio…",
    "已生成文字 · 可能领先实际播放": "Generated text may lead playback",
    "后台 · 待连接": "Backend · Offline",
    通话控制: "Call controls",
    静音麦克风: "Mute microphone",
    静音: "Mute",
    开始通话: "Start call",
    挂断: "End call",
    打断发声: "Interrupt",
    恢复播放: "Resume audio",
    播放音量: "Playback volume",
    字幕: "Captions",
    历史通话与完整录音: "Call recordings",
    刷新历史: "Refresh",
    "正在读取通话记录…": "Loading history…",
    "挂断后可回听或下载双方录音。":
        "Play or download both sides after the call.",
    加载更早通话: "Older calls",
    模型与会话: "Model & session",
    后台模型: "Backend model",
    "新通话生效，当前通话期间保持不变。": "Applies to new calls.",
    系统提示词预设: "System prompt",
    服务端默认: "Server default",
    "通用双工 + 委派": "Duplex + delegation",
    "通用双工 + 方言": "Duplex + dialect",
    "GUI agent · 仅预览": "GUI agent · Preview only",
    自定义: "Custom",
    通话录音已关闭: "Recording off",
    委派执行方式: "Delegation",
    关闭委派: "Off",
    调用后台执行: "Run on backend",
    仅预览委派指令: "Preview only",
    "GUI 预设仅预览指令。编辑后仍保留当前执行方式，仅对新通话生效。":
        "The GUI preset only previews tasks. Editing the prompt keeps the selected mode for the next call.",
    前台系统提示词: "Thinker system prompt",
    "留空使用服务端默认提示词。": "Leave blank for the server default.",
    "仅对新通话生效，通话期间保持不变。": "Applies to the next call.",
    使用默认: "Use default",
    填入默认后编辑: "Edit default",
    查看模型默认提示词: "Model default prompt",
    "服务就绪后显示。": "Waiting for service.",
    等待语音打断: "Waiting for interruption",
    "外放时直接插话。这里记录模型触发的停播；能量上升仅用于估计时间，不直接触发打断。":
        "Speak over the assistant to interrupt. This measures a model-triggered stop. Audio energy only estimates when you started speaking.",
    前台: "Thinker",
    "LLaDA-Live · 实时交互": "LLaDA-Live · Interactive",
    语音: "Speech",
    "LLaDA-Live Talker (MTP) · 流式语音": "LLaDA-Live Talker (MTP) · Streaming",
    后台: "Backend",
    检查中: "Checking",
    链路状态: "Diagnostics",
    前台决策: "Decision",
    块往返: "Round trip",
    待播音频: "Audio queued",
    已发送块: "Chunks sent",
    输入电平: "Input level",
    麦克风仅在通话或回声自检时启用:
        "Mic active only during calls and echo tests",
    全双工语音: "Full duplex",
    通话详情: "Call details",
    通话记录: "Call log",
    关闭侧栏: "Close panel",
    后台任务: "Tasks",
    文字记录: "Transcript",
    "复杂任务委派后，进度和结果会出现在这里。通话会继续进行。":
        "Task progress and results appear here while your call continues.",
    "前台输出的连续文字，仅作辅助记录。用户语音没有逐字转写。":
        "Assistant text only. Your own speech is not transcribed.",
    "通话文字将在这里记录。": "Your transcript will appear here.",
    本地录音片段: "Local clips",
    通话事件: "Events",
    导出通话记录: "Export call log",
    倾听中: "Listening",
    正在回应: "Responding",
    附和回应: "Acknowledging",
    重新倾听: "Listening again",
    等待后台: "Waiting for backend",
    处理中: "Running",
    正在暂停: "Pausing",
    已暂停: "Paused",
    正在恢复: "Resuming",
    已完成: "Completed",
    需要补充: "Needs input",
    正在取消: "Cancelling",
    已取消: "Cancelled",
    失败: "Failed",
    已中断: "Interrupted",
    "通话将自动录音并上传，所有可访问此服务的人都能回听。":
        "Calls are recorded and uploaded automatically. Anyone with service access can play them.",
    "仅在本页录音，刷新前请下载。":
        "Local recording only. Download before refreshing.",
    "委派指令 · ": "Task preview · ",
    "委派 · ": "Task · ",
    下载完整录音: "Download recording",
    重试保存: "Retry save",
    " · 双方通话": " · Both speakers",
    仅本页保存: "This page only",
    已保存到服务端: "Saved on server",
    "正在上传到服务端…": "Uploading…",
    "服务端保存失败：": "Save failed: ",
    等待上传: "Pending upload",
    "服务端已保存 ": "Saved calls · ",
    " 次通话": " total",
    "完整录音已保存到服务端，刷新后仍可回听、下载。":
        "Saved on server. Play or download after refreshing.",
    "录音尚未保存到服务端，请重试保存或先下载。":
        "Recording not saved. Retry or download locally.",
    "尚无已保存的历史通话。": "No saved calls yet.",
    "历史录音读取失败：": "Unable to load history: ",
    "，可点击刷新重试。": ". Refresh to retry.",
    "当前浏览器不支持完整通话录音。":
        "Full recording is unavailable in this browser.",
    "录音仅保留在本页，刷新前请下载。":
        "Local recording only. Download before refreshing.",
    "通话已结束，正在保存完整录音到服务端…": "Call ended. Saving to server…",
    "录音未保存：": "Recording not saved: ",
    "本次没有生成录音。": "No recording created.",
    浏览器录音失败: "Browser recording failed",
    "正在录制双方音频 · 挂断后可下载":
        "Recording both speakers · Download after the call",
    "自动 · ": "Auto · ",
    "麦克风 ": "Microphone ",
    已开启: "On",
    已关闭: "Off",
    浏览器未提供: "Unavailable",
    未知: "Unknown",
    "外放回声自检需要 HTTPS 和麦克风权限。":
        "The echo test requires a secure connection and mic access.",
    "请先配置本地测试音频 DUPLEX_SAMPLE_AUDIO。":
        "Configure a sample on the server first.",
    "第 2 轮 · 增强开启": "Pass 2 · Processing on",
    "第 1 轮 · 增强关闭": "Pass 1 · Processing off",
    "：采集房间底噪，请保持安静。": " · Measuring room noise. Stay quiet.",
    "：正在外放测试语音，请保持安静。": " · Playing test audio. Stay quiet.",
    "回声自检已结束。": "Echo test finished.",
    "未采集到足够音频，请检查麦克风后重试。":
        "Not enough audio. Check your mic and retry.",
    "外放收音：增强关 ": "Processing off ",
    " dBFS，增强开 ": " dBFS, on ",
    " dBFS，降低 ": " dBFS, reduction ",
    "AEC 实际已开启。": "AEC is active. ",
    "浏览器未确认 AEC 开启。": "Browser did not confirm AEC. ",
    "此比较包含降噪与自动增益；请接通后再测试说话打断。":
        "This includes noise and gain control. Try interrupting during a call.",
    "外放回声自检完成 · 收音降低 ": "Echo test complete · Reduction ",
    "回声自检未完成：": "Echo test failed: ",
    "连接中…": "Connecting…",
    结束回声自检: "Stop test",
    "模型已打断外放 · 无可靠能量起点":
        "Playback interrupted · No clear voice onset",
    "模型已打断外放 · 能量上升后约 ":
        "Playback interrupted · Voice onset to stop ~",
    "播放已暂停，点击“恢复播放”继续。":
        "Audio paused. Select Resume audio to continue.",
    "音频暂停过久，对话已结束。": "Audio paused too long. Call ended.",
    后台返回结果: "Backend results",
    本次通话的后台任务与结果: "Tasks and results for this call",
    完整结果: "Full result",
    口播摘要: "Spoken summary",
    "等待后台返回…": "Waiting for results…",
    "全部任务 (": "All tasks (",
    "任务已委派给 ": "Task sent to ",
    后台结果已返回: "Result received",
    资料来源: "Sources",
    恢复: "Resume",
    暂停: "Pause",
    取消: "Cancel",
    "系统提示词 · ": "System prompt · ",
    模型默认: "Model default",
    "底噪处理已更新 · ": "Noise gate updated · ",
    自动调整: "Auto",
    保留原始输入: "Raw input",
    "输入 ": "Input ",
    本块已归零: "Frame muted",
    本块保留: "Frame kept",
    " · 生效阈值 ": " · Threshold ",
    " · 正在估计底噪": " · Calibrating",
    " · 等待平稳底噪": " · Waiting for stable noise",
    " · 底噪 ": " · Noise floor ",
    "发送静音，继续接收回复": "Sending silence and receiving replies",
    "麦克风 · 低电平静音已归零": "Mic · Quiet input muted",
    "麦克风 · 输入电平 ": "Mic · Level ",
    录音回放中: "Replaying audio",
    麦克风片段: "Mic clip",
    "网络发送积压，对话已停止。请检查连接后重新开始。":
        "Network backlog. Check your connection and restart the call.",
    "麦克风与音频处理需要 HTTPS，请使用提供的 HTTPS 地址。":
        "Use HTTPS or localhost for microphone and audio access.",
    "浏览器无法访问麦克风，请确认 HTTPS 和麦克风权限。":
        "Check microphone permissions and use HTTPS or localhost.",
    "浏览器未确认回声消除开启，请查看左侧实际收音状态。":
        "Echo cancellation unconfirmed. Check the audio settings.",
    "录音输入 · 不适用": "Recorded input · N/A",
    "示例录音读取失败。": "Sample unavailable.",
    "请先选择一个音频文件。": "Choose an audio file first.",
    "请选择小于50 MB的录音。": "Choose a recording under 50 MB.",
    "音频处理器停止，请重新开始。": "Audio processor stopped. Please restart.",
    "连接推理服务超时。": "Connection timed out.",
    "连接失败，请检查端口与 HTTPS 证书。":
        "Check the port and TLS certificate.",
    "连接已关闭。": "Connection closed.",
    "连接已断开，请重新开始对话。": "Connection lost. Start another call.",
    麦克风正在发送: "Microphone active",
    本地示例音频回放: "Playing sample",
    上传录音回放: "Playing uploaded audio",
    "新会话 · 后台 ": "New call · Backend ",
    示例录音: "Sample",
    上传录音: "Audio file",
    " 秒": " s",
    "录音结束，继续等待回复": "Replay ended. Waiting for reply.",
    "录音回放结束，继续发送静音以接收后台结果。":
        "Replay ended. Sending silence while waiting for results.",
    "麦克风权限未开启，请在浏览器中允许后重试。":
        "Allow microphone access and retry.",
    通话已结束: "Call ended",
    麦克风未启用: "Microphone off",
    状态读取失败: "Status unavailable",
    "当前前台未提供默认提示词。": "No default prompt available.",
    "建议在双工预设上追加要求，过短的提示词可能导致模型无法正常回复。留空使用服务端默认，仅对新通话生效。":
        "Keep the duplex instructions and append your request. Short prompts can prevent replies. Leave blank for the server default. Changes apply to new calls.",
    "当前前台暂不支持自定义系统提示词。": "Custom prompts unavailable.",
    可接通: "Ready",
    准备中: "Starting",
    "后台执行已关闭，可预览委派": "Task preview only",
    "已连接 · 会话内可选模型": "Connected · Select a model",
    后台未连接: "Backend offline",
    服务连接失败: "Service offline",
    "已请求打断当前发声。": "Interruption requested.",
    取消静音: "Unmute",
    开启麦克风: "Enable mic",
    委派已关闭: "Delegation off",
    "仅预览委派指令，不调用后台": "Preview only · No backend calls",
    "后台 · ": "Backend · ",
    正在连接: "Connecting",
    "等待音频权限与通话接通。": "Waiting for permission and connection.",
    "可以随时开启新的通话。": "Start another call anytime.",
    回复已静音: "Output muted",
    正在通话: "In call",
    正在发声: "Speaking",
    "回复仍按播放时间推进。": "Playback continues while muted.",
    "你的声音与回复同时传输。": "Both sides are speaking.",
    "麦克风已静音，仍在接收回复。": "Mic muted. You can still hear replies.",
    "麦克风保持开启。": "Your mic stays on.",
    麦克风已静音: "Mic muted",
    "仍可接收对方的回应。": "You can still hear replies.",
    正在聆听: "Listening",
    "你的声音正在持续送入。": "Your mic is live.",
    "正在接收录音输入。": "Receiving recorded audio.",
    即将发声: "Starting playback",
    "回复音频已就绪。": "Audio ready.",
    "直接说话，无需按住按钮。": "Just speak. No need to hold a button.",
    "录音回放结束后，会继续接收回复。":
        "Replies continue after the recording ends.",
    未开启: "Off",
    录音输入: "Audio file",
    已静音: "Muted",
    有声音: "Voice detected",
    未播放: "Idle",
    音量为零: "Volume off",
    正在播放: "Playing",
    待播放: "Queued",
    安静: "Quiet",
    回声消除与自检: "Echo & speaker test",
    静音与降噪: "Noise gate & thresholds",
    编辑系统提示词: "Edit prompt",
    后台委派: "Delegation",
    模型与打断详情: "Models & interruptions",
    后台任务进行中: "Running tasks",
    另一路通话正在进行: "Another call is active",
    "通话失败，请查看服务日志。": "Call failed. Check the server log.",
};

// Translate only the original UI. Generated text, prompts and task data
// can contain identical phrases and must never enter this lookup.
let locale;

export function tr(label) {
    return locale === "en" ? (english[label] ?? label) : label;
}

export function initLanguage(onChange) {
    const select = document.getElementById("language");
    const key = "llada-live.language";
    try {
        const saved = localStorage.getItem(key);
        select.value = ["zh", "en"].includes(saved) ? saved : "auto";
    } catch {}

    const bindings = [];
    const walker = document.createTreeWalker(document, NodeFilter.SHOW_TEXT);
    for (let node = walker.nextNode(); node; node = walker.nextNode()) {
        const source = node.data.trim().replace(/\s+/g, " ");
        if (Object.hasOwn(english, source))
            bindings.push(() => {
                if (node.isConnected) node.data = tr(source);
            });
    }
    for (const attr of ["title", "placeholder", "aria-label", "data-empty"]) {
        for (const el of document.querySelectorAll("[" + attr + "]")) {
            const source = el.getAttribute(attr);
            if (Object.hasOwn(english, source))
                bindings.push(() => el.setAttribute(attr, tr(source)));
        }
    }
    function render() {
        const browser = navigator.languages?.[0] || navigator.language;
        const lang =
            select.value === "auto"
                ? /^zh(-|$)/i.test(browser)
                    ? "zh"
                    : "en"
                : select.value;
        if (lang === locale) return;
        const initial = !locale;
        locale = lang;
        document.documentElement.lang = lang === "zh" ? "zh-CN" : "en";
        for (const apply of bindings) apply();
        if (!initial) onChange();
    }
    select.onchange = () => {
        try {
            if (select.value === "auto") localStorage.removeItem(key);
            else localStorage.setItem(key, select.value);
        } catch {}
        render();
    };
    window.addEventListener("languagechange", render);
    render();
}
