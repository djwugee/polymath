import os
import sys
import subprocess
from math import log2, pow # For get_key

import numpy as np
import librosa
import crepe
import soundfile # Not directly used but librosa might need it implicitly or for some formats.
from numba import cuda # For GPU management
from sf_segmenter.segmenter import Segmenter # For get_segments
import tensorflow as tf
from basic_pitch import ICASSP_2022_MODEL_PATH
from basic_pitch.inference import predict_and_save

import config # For constants like DEFAULT_SILENCE_THRESHOLD, BIT_DEPTH, NEG_80_POINT_8_DB

# Module level model, loaded when first needed by extractMIDI
basic_pitch_model = None

################## AUDIO FEATURE HELPERS ##################

def root_mean_square(data):
    return float(np.sqrt(np.mean(np.square(data))))

def loudness_of(data):
    return root_mean_square(data)

def normalized(list_data): # Renamed 'list' to 'list_data' to avoid shadowing built-in
    """Given an audio buffer, return it with the loudest value scaled to 1.0"""
    return list_data.astype(np.float32) / float(np.amax(np.abs(list_data)))

def start_of(list_data, threshold=None, samples_before=1): # Renamed 'list'
    # Use config's threshold if none is provided.
    if threshold is None:
        threshold = config.DEFAULT_SILENCE_THRESHOLD
    
    # The rest of the logic uses BIT_DEPTH from config
    if int(threshold) != threshold: # If threshold is a ratio, convert to absolute
        threshold = threshold * float(2 ** (config.BIT_DEPTH - 1))
    index = np.argmax(np.absolute(list_data) > threshold)
    if index > (samples_before - 1):
        return index - samples_before
    else:
        return 0

def end_of(list_data, threshold=None, samples_after=1): # Renamed 'list'
    if threshold is None:
        threshold = config.DEFAULT_SILENCE_THRESHOLD

    if int(threshold) != threshold: # If threshold is a ratio, convert to absolute
        threshold = threshold * float(2 ** (config.BIT_DEPTH - 1))
    rev_index = np.argmax(
        np.flipud(np.absolute(list_data)) > threshold
    )
    if rev_index > (samples_after - 1):
        return len(list_data) - (rev_index - samples_after)
    else:
        return len(list_data)

def trim_data(
    data,
    start_threshold=None, # Will default to config.DEFAULT_SILENCE_THRESHOLD in start_of
    end_threshold=None    # Will default to config.DEFAULT_SILENCE_THRESHOLD in end_of
):
    # Pass None to let start_of/end_of use the default from config
    start = start_of(data, start_threshold if start_threshold is not None else config.DEFAULT_SILENCE_THRESHOLD)
    end = end_of(data, end_threshold if end_threshold is not None else config.DEFAULT_SILENCE_THRESHOLD)
    return data[start:end]

def load_and_trim(file):
    y, rate = librosa.load(file, mono=True)
    y = normalized(y)
    trimmed = trim_data(y) # trim_data will use default thresholds from config
    return trimmed, rate

def get_loudness(file):
    loudness = -1
    try:
        audio, rate = load_and_trim(file)
        loudness = loudness_of(audio)
    except Exception as e:
        # Keep sys.stderr for critical errors if this module is run standalone
        # Or consider logging if part of a larger application
        sys.stderr.write(f"Failed to get loudness for {file}: {e}\n")
    return loudness

def get_volume(file):
    volume_rms = -1 # Renamed to avoid conflict if we return dict
    avg_volume_rms = -1
    loudness_val = -1 # Renamed
    try:
        audio, rate = load_and_trim(file)
        volume_rms_frames = librosa.feature.rms(y=audio)[0]
        avg_volume_rms = np.mean(volume_rms_frames)
        loudness_val = loudness_of(audio) # Calculated again, could reuse from load_and_trim if optimized
    except Exception as e:
        sys.stderr.write(f"Failed to get Volume and Loudness on {file}: {e}\n")
    return volume_rms_frames, avg_volume_rms, loudness_val # Return frames too

def get_key(freq):
    A4 = 440
    C0 = A4*pow(2, -4.75)
    name = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    if freq == 0: # Avoid math error for 0 frequency
        return "N/A" 
    h = round(12*log2(freq/C0))
    octave = h // 12
    n = h % 12
    return name[n] + str(octave)

def get_average_pitch(pitch_data): # Renamed 'pitch' to 'pitch_data'
    pitches = []
    confidences_thresh = 0.8
    for time, freq, confidence in pitch_data: # Assuming pitch_data is list of (time, freq, confidence)
        if confidence > confidences_thresh:
            pitches.append(freq)
    
    if len(pitches) > 0:
        average_frequency = np.array(pitches).mean()
        average_key = get_key(average_frequency)
    else:
        average_frequency = 0
        average_key = get_key(0) # "N/A"
    return average_frequency, average_key

def get_intensity(y, sr, beats):
    CQT = librosa.cqt(y=y, sr=sr, fmin=librosa.note_to_hz('A1'))
    freqs = librosa.cqt_frequencies(CQT.shape[0], fmin=librosa.note_to_hz('A1'))
    perceptual_CQT = librosa.perceptual_weighting(CQT**2, freqs, ref=np.max)
    CQT_sync = librosa.util.sync(perceptual_CQT, beats, aggregate=np.median)
    return CQT_sync

def get_pitch(y_harmonic, sr, beats):
    C = librosa.feature.chroma_cqt(y=y_harmonic, sr=sr)
    C_sync = librosa.util.sync(C, beats, aggregate=np.median)
    return C_sync

def get_timbre(y, sr, beats):
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    log_S = librosa.power_to_db(S, ref=np.max)
    mfcc = librosa.feature.mfcc(S=log_S, n_mfcc=13)
    delta_mfcc  = librosa.feature.delta(mfcc)
    delta2_mfcc = librosa.feature.delta(mfcc, order=2)
    M = np.vstack([mfcc, delta_mfcc, delta2_mfcc])
    M_sync = librosa.util.sync(M, beats)
    return M_sync

def get_segments(audio_file):
    segmenter = Segmenter() # Consider making segmenter a global/cached object if performance is an issue
    boundaries, labs = segmenter.proc_audio(audio_file)
    return boundaries,labs 

def get_pitch_dnn(audio_file):
    pitch = []
    audio, sr = librosa.load(audio_file)
    # Make sure model_capacity matches what's available if not default "full"
    time, frequency, confidence, activation = crepe.predict(audio, sr, model_capacity="tiny", viterbi=True, center=True, step_size=10, verbose=0) # verbose=0 for less output
    for i in range(len(time)):
        pitch.append((time[i],frequency[i],confidence[i])) # Store as tuple
    return pitch

def stemsplit(destination_file_path, demucsmodel='htdemucs_6s'):
    # Demucs typically works on a directory, but can take a file.
    # It will create a subdirectory in 'separated/' named after the model.
    # The output path will be like: separated/<demucsmodel>/<original_filename_without_ext>/<stem.wav>
    # This function is called with `file` which is often `library/audioid.wav`
    # So `destination` should be this file path.
    print(f"Running stemsplit on: {destination_file_path} with model {demucsmodel}")
    # Ensure the output directory structure expected by get_audio_features exists or is handled.
    # Demucs itself creates `separated/<model_name>/<input_name>/`
    # We might need to adjust where get_audio_features looks for these stems if it's not already correct.
    # The call in get_audio_features is:
    # path = os.path.join(config.SEPARATED_HTDEMUCS_DIR, file_id, stem +'.wav')
    # This implies SEPARATED_HTDEMUCS_DIR is 'separated/htdemucs_6s'.
    # And file_id is the name of the directory demucs will create.
    # So, `destination_file_path` should be the input audio file.
    subprocess.run(["demucs", destination_file_path, "-o", config.SEPARATED_DIR, "-n", demucsmodel])


################## MIDI EXTRACTION ##################

def extractMIDI(audio_paths, output_dir):
    global basic_pitch_model
    if basic_pitch_model is None:
        print("Loading Basic Pitch model for MIDI extraction...")
        try:
            basic_pitch_model = tf.saved_model.load(str(ICASSP_2022_MODEL_PATH))
            print("Basic Pitch model loaded successfully.")
        except Exception as e:
            sys.stderr.write(f"Error loading Basic Pitch model: {e}\n")
            return # Cant proceed without model

    print(f'- Extracting MIDI for {len(audio_paths)} files to {output_dir}')
    save_midi = True
    sonify_midi = False # Usually false unless specifically needed
    save_model_outputs = False
    save_notes = False

    # predict_and_save expects a list of paths and a directory
    try:
        predict_and_save(audio_path_list=audio_paths,
                         output_directory=output_dir,
                         save_midi=save_midi,
                         sonify_midi=sonify_midi,
                         save_model_outputs=save_model_outputs,
                         save_notes=save_notes,
                         model_or_model_path=basic_pitch_model) # Pass the loaded model
        print("MIDI extraction complete.")
    except Exception as e:
        sys.stderr.write(f"Error during MIDI extraction: {e}\n")


################## MAIN FEATURE FUNCTION ##################

def get_audio_features(file_path, file_id, extract_midi_flag=False): # Renamed params for clarity
    print(f"------------------------------ get_audio_features for: {file_id} ({file_path}) ------------------------------")
    
    print('1/8 Segmentation')
    segments_boundaries, segments_labels = get_segments(file_path)
   
    print('2/8 Pitch Tracking (DNN)')
    frequency_frames_dnn = get_pitch_dnn(file_path) # list of (time, freq, confidence)
    average_frequency, average_key = get_average_pitch(frequency_frames_dnn)
    
    print('3/8 Load Sample')
    y, sr = librosa.load(file_path, sr=None) # Load full audio for other features
    song_duration = librosa.get_duration(y=y, sr=sr)
    
    print('4/8 Harmonic-Percussive Separation')
    y_harmonic, y_percussive = librosa.effects.hpss(y)
    
    print('5/8 Beat Tracking')
    # Use y_percussive for onset strength for potentially better beat tracking
    onset_env = librosa.onset.onset_strength(y=y_percussive, sr=sr)
    tempo, beats_idx = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr, trim=False)
    # beats_idx are frame indices, convert to time for storage if needed
    beats_time = librosa.frames_to_time(beats_idx, sr=sr)

    print('6/8 Feature Extraction (Intensity, Pitch Chroma, Timbre MFCC)')
    CQT_sync = get_intensity(y, sr, beats_idx) # y or y_harmonic? Original used y.
    C_sync = get_pitch(y_harmonic, sr, beats_idx)
    M_sync = get_timbre(y, sr, beats_idx) # y or y_harmonic? Original used y.
    
    # Volume and Loudness are calculated on the original trimmed audio by get_volume
    # get_volume returns (rms_frames, avg_rms, loudness)
    volume_rms_frames, avg_volume_rms, loudness_val = get_volume(file_path)
   
    print('7/8 Feature Aggregation')
    # .T might not be needed if librosa returns them as 1D arrays already.
    # np.mean will work on multi-dim arrays by default over all elements.
    # Ensure these are aggregated correctly (e.g. mean across frames)
    intensity_val = np.mean(CQT_sync)
    pitch_val = np.mean(C_sync) # This is chroma, not to be confused with DNN pitch
    timbre_val = np.mean(M_sync)

    if cuda.is_available():
        print('Cleaning up GPU memory (if used by Crepe or other processes)')
        # This resets the current CUDA device. Useful if Crepe/TF used GPU.
        try:
            device = cuda.get_current_device()
            device.reset()
        except Exception as e:
            sys.stderr.write(f"Error resetting CUDA device: {e}\n")

    print('8/8 Splitting Stems (Demucs)')
    # Stemsplit needs the original audio file path
    stemsplit(file_path, 'htdemucs_6s') # model name can be a parameter

    if extract_midi_flag:
        print("--- Initiating MIDI Extraction ---")
        # MIDI extraction is usually done on source audio or specific stems.
        # Here, it's on a list of stems.
        stems_for_midi = ['bass', 'drums', 'guitar', 'other', 'piano', 'vocals']
        audio_paths_for_midi = []
        # The path for stems from demucs is <separated_dir>/<model_name>/<file_id_dir>/<stem_name>.wav
        # config.SEPARATED_HTDEMUCS_DIR is 'separated/htdemucs_6s'
        # file_id is the name of the directory demucs creates (from input filename)
        # This needs careful path construction. `file_id` in `get_audio_features` is the *unique ID* for the track.
        # Demucs creates a folder based on the *input filename* of `stemsplit`.
        # If `file_path` for `stemsplit` was `library/some_audio_id.wav`, demucs output dir is `separated/htdemucs_6s/some_audio_id/`.
        # So, `file_id` here should be the basename of `file_path` without extension.
        demucs_output_folder_name = os.path.splitext(os.path.basename(file_path))[0]
        
        midi_output_dir = os.path.join(config.SEPARATED_HTDEMUCS_DIR, demucs_output_folder_name)
        # Ensure this output directory exists if predict_and_save doesn't create it
        os.makedirs(midi_output_dir, exist_ok=True)

        for stem_name in stems_for_midi:
            stem_path = os.path.join(midi_output_dir, stem_name + '.wav')
            if os.path.exists(stem_path):
                audio_paths_for_midi.append(stem_path)
            else:
                print(f"Warning: Stem file not found for MIDI extraction: {stem_path}")
        
        if audio_paths_for_midi:
            # The output_dir for extractMIDI should be where the .mid files are saved.
            # Let's save them alongside the stems.
            extractMIDI(audio_paths_for_midi, midi_output_dir)
        else:
            print("No stem files found for MIDI extraction.")
            
    # Store aggregated features and frame-based features if needed by other parts of app
    audio_features = {
        "id": file_id, # The unique ID passed to the function
        "tempo": tempo,
        "duration": song_duration,
        "timbre": timbre_val,
        # "timbre_frames": M_sync, # Potentially large, store if necessary
        "pitch_chroma": pitch_val, # Distinguish from DNN pitch
        # "pitch_chroma_frames": C_sync,
        "intensity": intensity_val,
        # "intensity_frames": CQT_sync,
        "volume_rms_avg": avg_volume_rms,
        # "volume_rms_frames": volume_rms_frames, # Potentially large
        "loudness": loudness_val,
        "beats_time": beats_time, # Store beat times
        "segments_boundaries": segments_boundaries,
        "segments_labels": segments_labels,
        "frequency_frames_dnn": frequency_frames_dnn, # Full pitch contour
        "frequency_avg_dnn": average_frequency,
        "key_dnn": average_key
    }
    return audio_features

# Example of how default_silence_threshold was calculated, now directly from config
# neg80point8db = 0.00009120108393559096 (from config.NEG_80_POINT_8_DB)
# bit_depth = 16 (from config.BIT_DEPTH)
# default_silence_threshold = (config.NEG_80_POINT_8_DB * (2 ** (config.BIT_DEPTH - 1))) * 4
# This is now config.DEFAULT_SILENCE_THRESHOLD
# The functions start_of, end_of, trim_data now use config.DEFAULT_SILENCE_THRESHOLD and config.BIT_DEPTH correctly.

```
