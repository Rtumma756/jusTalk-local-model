// Warm-load timing: models already in ./.cache — what the user waits on 2nd open.
import { pipeline, env } from '@huggingface/transformers';
env.cacheDir = './.cache';
env.allowLocalModels = true;

for (const [task, model, opts] of [
  ['translation', 'Xenova/nllb-200-distilled-600M', { dtype: 'q8' }],
  ['automatic-speech-recognition', 'onnx-community/whisper-tiny', { dtype: 'q4' }],
  ['text-to-speech', 'Xenova/mms-tts-hin', {}],
]) {
  const t0 = Date.now();
  const pipe = await pipeline(task, model, opts);
  console.log(`${model}: warm load ${((Date.now() - t0) / 1000).toFixed(1)}s`);
  pipe.dispose?.();
}
console.log('done');
process.exit(0);
