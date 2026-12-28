// Streaming resampling and zero-output contract of the delivered capture path.
const fs=require('fs'),vm=require('vm'),assert=require('assert'),path=require('path');
for(const rate of [16000,44100,48000])for(const chunk of [3200,6400]){
 const packets=[],levels=[];let Processor;
 class Base{constructor(){this.port={postMessage:p=>{if(p.samples)packets.push(new Float32Array(p.samples));else levels.push(p);}};}}
 const ctx={AudioWorkletProcessor:Base,Float32Array,Math,sampleRate:rate,currentTime:0,registerProcessor:(name,p)=>Processor=p};
 vm.createContext(ctx);vm.runInContext(fs.readFileSync(path.resolve(__dirname,'../static/audio-worklet.js'),'utf8'),ctx);
 const p=new Processor({processorOptions:{chunkSamples:chunk}}),blocks=Math.ceil(rate*10/128);
 for(let b=0;b<blocks;b++){
  ctx.currentTime=b*128/rate;const input=Float32Array.from({length:128},(_,i)=>.1*Math.sin(2*Math.PI*400*(b*128+i)/rate));
  const output=new Float32Array(128).fill(1);p.process([[input]],[[output]]);assert(output.every(x=>x===0),'microphone looped back to speaker');
 }
 const joined=Float32Array.from(packets.flatMap(a=>[...a]));assert(packets.every(a=>a.length===chunk));assert(joined.every(Number.isFinite));
 let error=0;for(let k=0;k<joined.length;k++)error=Math.max(error,Math.abs(joined[k]-.1*Math.sin(2*Math.PI*400*k/16000)));
 assert(error<.0001,{rate,error});const expected=rate===16000?blocks*128:Math.ceil((blocks*128-1)/(rate/16000));assert.equal(joined.length+p.offset,expected,'resampling drift');assert(levels.length>=499&&levels.length<=501);
 console.log('WORKLET_PASS',{rate,chunk,packets:packets.length,max_error:error});
}

{let Processor;const packets=[];const ctx={AudioWorkletProcessor:class{constructor(){this.port={postMessage:p=>{if(p.samples)packets.push(p);}};}},Float32Array,Math,sampleRate:16000,currentTime:0,registerProcessor:(n,p)=>Processor=p};vm.createContext(ctx);vm.runInContext(fs.readFileSync(path.resolve(__dirname,'../static/audio-worklet.js'),'utf8'),ctx);const p=new Processor({processorOptions:{chunkSamples:3200}});for(let i=0;i<25;i++){ctx.currentTime=i*128/16000;p.process([],[[new Float32Array(128)]]);}assert.equal(packets.length,1);assert.equal(packets[0].rms,0);assert(new Float32Array(packets[0].samples).every(x=>x===0));console.log('WORKLET_SILENCE_CONTINUATION_PASS');}
const base=new URL('.', 'https://example.org/proxy/demo/');assert.equal(new URL('api/conversation',base).href.replace(/^http/,'ws'),'wss://example.org/proxy/demo/api/conversation');
