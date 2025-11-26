import * as mm from '@magenta/music/esm/core';
import * as tf from '@tensorflow/tfjs';

const CHECKPOINT_URL = 'https://storage.googleapis.com/magentadata/js/checkpoints/transcription/onsets_frames_uni';

let model;

async function initializeModel() {
    if (!model) {
        model = new mm.OnsetsAndFrames(CHECKPOINT_URL);
        await model.initialize();
        console.log('Model initialized');
        self.postMessage({ type: 'model-ready' });
    }
}

self.onmessage = async (event) => {
    const { type, audioData } = event.data;
    if (type === 'transcribe') {
        await initializeModel();

        if (model) {
            const noteSequence = await model.transcribeFromAudio(audioData);
            self.postMessage({ type: 'transcription', data: noteSequence });
        } else {
            console.error('Model not initialized');
        }
    }
};
