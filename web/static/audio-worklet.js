// Shared input/output AudioContext, following the delivery's capture-worklet.js.
// Linear streaming resampling only; browser AEC/NS/AGC precede this processor.
class CaptureProcessor extends AudioWorkletProcessor {
    constructor(options) {
        super();
        this.length = options.processorOptions.chunkSamples;
        this.buffer = new Float32Array(this.length);
        this.offset = 0;
        this.energy = 0;
        this.total = 0;
        this.position = 0;
        this.previous = 0;
        this.origin = null;
        this.levelCount = 0;
        this.levelEnergy = 0;
    }
    process(inputs, outputs) {
        for (const output of outputs)
            for (const channel of output) channel.fill(0);
        const input = inputs[0]?.[0]?.length
            ? inputs[0][0]
            : new Float32Array(outputs[0]?.[0]?.length || 128);
        if (this.origin === null) this.origin = currentTime;
        const start = this.total,
            limit = start + input.length - (sampleRate === 16000 ? 0 : 1),
            ratio = sampleRate / 16000;
        while (this.position < limit) {
            const floor = Math.floor(this.position),
                index = floor - start;
            const a = index < 0 ? this.previous : input[index],
                b = input[index + 1] ?? a;
            const v = a + (b - a) * (this.position - floor);
            this.position += ratio;
            this.buffer[this.offset++] = v;
            this.energy += v * v;
            this.levelEnergy += v * v;
            this.levelCount++;
            if (this.levelCount === 320) {
                this.port.postMessage({
                    type: "level",
                    rms: Math.sqrt(this.levelEnergy / 320),
                    at: this.origin + this.position / sampleRate,
                });
                this.levelCount = 0;
                this.levelEnergy = 0;
            }
            if (this.offset === this.length) {
                const packet = this.buffer;
                this.port.postMessage(
                    {
                        samples: packet.buffer,
                        rms: Math.sqrt(this.energy / this.length),
                        end_time: this.origin + this.position / sampleRate,
                    },
                    [packet.buffer],
                );
                this.buffer = new Float32Array(this.length);
                this.offset = 0;
                this.energy = 0;
            }
        }
        this.previous = input[input.length - 1];
        this.total += input.length;
        return true;
    }
}
registerProcessor("duplex-capture", CaptureProcessor);
