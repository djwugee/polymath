import * as mm from '@magenta/music/esm/core';
import { Visualizer } from '@magenta/music/esm/core/visualizer';

const audioFileInput = document.getElementById('audio-file');
const transcribeButton = document.getElementById('transcribe-button');
const resultsDiv = document.getElementById('results');
const visualizerContainer = document.getElementById('visualizer-container');

let worker;
let visualizer;

function initWorker() {
    worker = new Worker(new URL('./transcribe-worker.js', import.meta.url), { type: 'module' });

    worker.onmessage = (event) => {
        const { type, data } = event.data;
        if (type === 'transcription') {
            resultsDiv.textContent = 'Transcription complete!';

            // Create a new visualizer
            visualizer = new Visualizer(data, visualizerContainer);

            // Add an export button
            const exportButton = document.createElement('button');
            exportButton.textContent = 'Export MIDI';
            exportButton.addEventListener('click', () => {
                const midiData = mm.sequenceProtoToMidi(data);
                const midiBlob = new Blob([midiData], { type: 'audio/midi' });
                const url = URL.createObjectURL(midiBlob);
                const a = document.createElement('a');
                a.href = url;
                a.download = 'transcription.mid';
                a.click();
                URL.revokeObjectURL(url);
            });
            resultsDiv.appendChild(exportButton);

        } else if (type === 'model-ready') {
            transcribeButton.disabled = false;
            transcribeButton.textContent = 'Transcribe';
        }
    };
}

transcribeButton.addEventListener('click', async () => {
    const file = audioFileInput.files[0];
    if (file) {
        if (!worker) {
            initWorker();
            transcribeButton.disabled = true;
            transcribeButton.textContent = 'Loading model...';
        }

        resultsDiv.textContent = 'Decoding audio...';
        visualizerContainer.innerHTML = ''; // Clear previous results

        const audioContext = new AudioContext();
        const audioBuffer = await file.arrayBuffer();
        const decodedData = await audioContext.decodeAudioData(audioBuffer);
        const float32Array = decodedData.getChannelData(0);

        resultsDiv.textContent = 'Transcribing...';
        worker.postMessage({ type: 'transcribe', audioData: float32Array });
    } else {
        resultsDiv.textContent = 'Please select an audio file.';
    }
});

initWorker();
