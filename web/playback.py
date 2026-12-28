"""Bound delivered audio by the browser's AudioContext playback acknowledgments."""

import asyncio


class PlaybackWindow:
    def __init__(self, lead_seconds=0.4):
        self.lead_seconds = lead_seconds
        self.epoch = 0
        self.sent = {}
        self.played = {}
        self.changed = asyncio.Condition()

    async def cancel(self, epoch):
        async with self.changed:
            self.epoch = max(self.epoch, epoch)
            self.sent.clear()
            self.played.clear()
            self.changed.notify_all()

    async def acknowledge(self, speech_id, epoch, samples):
        if not isinstance(samples, int) or isinstance(samples, bool) or samples < 0:
            raise ValueError("播放进度无效。")
        async with self.changed:
            if epoch != self.epoch or speech_id not in self.sent:
                return
            if samples > self.sent[speech_id]:
                raise ValueError("播放进度超过已发送音频。")
            self.played[speech_id] = max(samples, self.played.get(speech_id, 0))
            self.changed.notify_all()

    async def admit(self, packet):
        sid, epoch = packet["speech_id"], packet["epoch"]
        end, rate = packet["audio_samples_end"], packet["sample_rate"]
        async with self.changed:
            # A single native frame must fit the window. No generated text or
            # TTS completion event is used as evidence of audible playback.
            while epoch >= self.epoch and (
                sum(self.sent[k] - self.played.get(k, 0) for k in self.sent)
                + packet["samples"]
                > self.lead_seconds * rate
            ):
                await asyncio.wait_for(self.changed.wait(), 30)
            if epoch < self.epoch:
                return False
            self.epoch = epoch
            self.sent[sid] = end
            return True
