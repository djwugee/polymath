import os
import librosa
import numpy as np
import soundfile as sf
import pyrubberband as pyrb
import config # For PROCESSED_DIR, SEPARATED_HTDEMUCS_DIR
from feature_extraction import extractMIDI # For MIDI extraction within quantization

def quantizeAudio(vid, bpm=120, keepOriginalBpm=False, pitchShiftFirst=False, extractMidi_flag=False): # Renamed extractMidi to extractMidi_flag
    print(f"Quantize Audio: Target BPM {bpm}",
          f"-- id: {vid.id}",
          f"original_bpm: {round(vid.audio_features.get('tempo', 0), 2)}", # Use .get for safety
          f"frequency: {round(vid.audio_features.get('frequency_avg_dnn', 0), 2)}",
          f"key: {vid.audio_features.get('key_dnn', 'N/A')}",
          # Assuming 'timbre' is a feature you want to display; ensure it exists
          f"timbre: {round(vid.audio_features.get('timbre', 0), 2)}", 
          f"name: {vid.name}",
          f'keepOriginalBpm: {keepOriginalBpm}')

    # Ensure vid.audio (source audio path) and vid.audio_features are valid
    if not hasattr(vid, 'audio') or not os.path.exists(vid.audio):
        print(f"Error: Audio file for video ID {vid.id} not found at {getattr(vid, 'audio', 'N/A')}")
        return
    if not hasattr(vid, 'audio_features') or not vid.audio_features:
        print(f"Error: Audio features for video ID {vid.id} not found.")
        return
    
    original_tempo = vid.audio_features.get('tempo')
    if original_tempo is None:
        print(f"Error: Original tempo not found in audio features for video ID {vid.id}.")
        return # Cannot proceed without original tempo for some operations

    # Load audio file
    y, sr = librosa.load(vid.audio, sr=None)

    # Keep Original Song BPM
    if keepOriginalBpm:
        bpm = float(original_tempo)
        print(f'Keeping original audio file BPM: {bpm}')
    # Pitch Shift audio file to desired BPM first (WORK IN PROGRESS - requires careful implementation)
    elif pitchShiftFirst:
        print(f'Pitch Shifting audio to desired BPM {bpm} (Feature is WIP)')
        # This section remains a work in progress as noted in original code
        # speed_factor = bpm / original_tempo
        # sr_stretched = int(sr / speed_factor)
        # y = librosa.resample(y=y, orig_sr=sr, target_sr=sr_stretched)
        # y = librosa.resample(y, orig_sr=sr_stretched, target_sr=44100) # Resample back to a standard rate
        pass # Placeholder for WIP

    # Extract beat frames (use original y for this, before time stretching)
    y_harmonic, y_percussive = librosa.effects.hpss(y)
    current_tempo, beat_frames_idx = librosa.beat.beat_track(
        onset_envelope=librosa.onset.onset_strength(y=y_percussive, sr=sr), 
        sr=sr, 
        trim=False
    )
    # If keepOriginalBpm is False, current_tempo here is the original detected tempo,
    # and bpm is the target. If True, bpm would have been set to current_tempo.
    
    # Generate metronome based on target BPM
    # fixed_beat_times = librosa.beat.frames_to_time(np.arange(len(beat_frames_idx)), sr=sr) # This is incorrect
    # Correct approach for fixed beat times:
    # Duration of the song in seconds
    duration_sec = librosa.get_duration(y=y, sr=sr)
    # Number of beats at the target BPM
    num_target_beats = int(np.ceil(duration_sec * (bpm / 60.0)))
    # Times for these beats
    fixed_beat_times = np.linspace(0, duration_sec, num_target_beats, endpoint=False) # Or other beat generation strategies
    fixed_beat_frames_idx = librosa.time_to_samples(fixed_beat_times, sr=sr)


    # Construct time map for pyrubberband
    # time_map needs (source_frame, target_frame)
    # Source frames are actual detected beat_frames_idx
    # Target frames should align these to the new 'fixed' beat grid if stretching
    time_map = []

    # If we are actually changing the tempo
    if not keepOriginalBpm or (keepOriginalBpm and abs(original_tempo - bpm) > 0.1): # check if tempo is different
        # Align source beats to a new grid based on target bpm
        # This is a common approach: map original beat N to target beat N's time * (original_tempo/target_tempo)
        # For pyrb.timemap_stretch, we map source beat times to target beat times.
        source_beat_times = librosa.frames_to_time(beat_frames_idx, sr=sr)
        target_beat_times_for_source_beats = []
        # For each source beat, calculate its new target time
        for i in range(len(source_beat_times)):
             # Simple linear scaling of time based on tempo ratio
            target_beat_times_for_source_beats.append(source_beat_times[i] * (original_tempo / bpm))

        time_map = list(zip(beat_frames_idx, librosa.time_to_samples(target_beat_times_for_source_beats, sr=sr)))
        
        # Add start and end markers to the time_map to cover the whole audio
        if not time_map or time_map[0][0] != 0:
            time_map.insert(0, (0, 0))
        
        original_length_samples = len(y)
        # Estimate the new length based on tempo ratio
        new_length_samples = int(original_length_samples * (original_tempo / bpm))

        if not time_map or time_map[-1][0] < original_length_samples:
            time_map.append((original_length_samples, new_length_samples))

    else: # No tempo change, create a 1:1 map just in case pyrb needs it, or skip stretching
        print("Tempo is the same or keepOriginalBpm is true with same tempo. No time stretching applied via complex map.")
        # If no stretching, pyrb.timemap_stretch with identity map or just use original y
        strechedaudio = y # Or y.copy() if further in-place ops are done


    if time_map: # If there's a map, perform stretching
        print(f'- Quantizing Audio: Stretching from {original_tempo} to {bpm} BPM')
        try:
            strechedaudio = pyrb.timemap_stretch(y, sr, time_map)
        except Exception as e:
            print(f"Error during timemap_stretch: {e}")
            print("Using original audio due to stretch error.")
            strechedaudio = y.copy() # Fallback to original audio
    else: # No stretching needed or map couldn't be formed
        strechedaudio = y


    # Define path elements using audio features (use .get for safety)
    key_feature = vid.audio_features.get('key_dnn', 'N_A')
    freq_feature = round(vid.audio_features.get('frequency_avg_dnn', 0), 2)
    timbre_feature = round(vid.audio_features.get('timbre', 0), 2) # Ensure 'timbre' exists
    original_tempo_feature = int(vid.audio_features.get('tempo', 0))

    path_suffix = (
        f"Key_{key_feature}_Freq_{freq_feature}_Timbre_{timbre_feature}_"
        f"BPM_Orig_{original_tempo_feature}_Target_{int(bpm)}"
    ).replace("/", "_") # Ensure key does not create subdir
    
    path_prefix = f"{vid.id} - {vid.name}".replace("/", "_").replace(":", "_") # Sanitize

    processed_audiofilepaths = []
    
    # Save main quantized audio to disk
    main_quantized_filename = f"{path_prefix} - {path_suffix}.wav"
    main_quantized_path = os.path.join(config.PROCESSED_DIR, main_quantized_filename)
    sf.write(main_quantized_path, strechedaudio, sr)
    processed_audiofilepaths.append(main_quantized_path)
    print(f"Saved main quantized audio: {main_quantized_path}")

    # Process and save stems
    stems_to_quantize = ['bass', 'drums', 'guitar', 'other', 'piano', 'vocals']
    # Demucs output folder for this vid.id (based on original filename for stemsplit)
    # The `file_id` used in `get_audio_features` for `stemsplit` is the base of `vid.audio`
    demucs_output_folder_name = os.path.splitext(os.path.basename(vid.audio))[0]
    stems_source_dir = os.path.join(config.SEPARATED_HTDEMUCS_DIR, demucs_output_folder_name)


    for stem_name in stems_to_quantize:
        stem_source_path = os.path.join(stems_source_dir, stem_name + '.wav')
        if os.path.exists(stem_source_path):
            print(f"- Quantizing Stem: {stem_name} from {stem_source_path}")
            y_stem, sr_stem = librosa.load(stem_source_path, sr=None)
            
            # Apply the same time map for stretching the stem
            if time_map:
                try:
                    stretched_stem_audio = pyrb.timemap_stretch(y_stem, sr_stem, time_map)
                except Exception as e:
                    print(f"Error stretching stem {stem_name}: {e}. Using original stem audio.")
                    stretched_stem_audio = y_stem.copy()
            else:
                stretched_stem_audio = y_stem # No stretch if no time_map

            stem_quantized_filename = f"{path_prefix} - Stem_{stem_name} - {path_suffix}.wav"
            stem_quantized_path = os.path.join(config.PROCESSED_DIR, stem_quantized_filename)
            sf.write(stem_quantized_path, stretched_stem_audio, sr_stem)
            processed_audiofilepaths.append(stem_quantized_path)
            print(f"Saved quantized stem: {stem_quantized_path}")
        else:
            print(f"Stem not found, skipping: {stem_source_path}")

    # Optional: Metronome click track
    click_track_enabled = False # Set to True to enable
    if click_track_enabled and fixed_beat_times is not None and len(fixed_beat_times) > 0:
        # Ensure clicks are generated for the length of the stretched audio
        stretched_duration_sec = librosa.get_duration(y=strechedaudio, sr=sr)
        clicks_audio = librosa.clicks(times=fixed_beat_times[fixed_beat_times <= stretched_duration_sec], sr=sr)
        # Ensure clicks_audio is not longer than strechedaudio
        if len(clicks_audio) > len(strechedaudio):
            clicks_audio = clicks_audio[:len(strechedaudio)]
        
        click_track_filename = f"{path_prefix} - CLICK_BPM_{int(bpm)}.wav"
        click_track_path = os.path.join(config.PROCESSED_DIR, click_track_filename)
        sf.write(click_track_path, clicks_audio, sr)
        print(f"Saved click track: {click_track_path}")

    # MIDI Extraction for quantized files
    if extractMidi_flag and processed_audiofilepaths:
        print(f"--- Initiating MIDI Extraction for {len(processed_audiofilepaths)} quantized files ---")
        # MIDI files will be saved in the same PROCESSED_DIR alongside their respective .wav files
        extractMIDI(processed_audiofilepaths, config.PROCESSED_DIR)
    elif extractMidi_flag:
        print("MIDI extraction requested, but no processed audio files available.")

    print(f"Quantization complete for {vid.id}. Processed {len(processed_audiofilepaths)} files.")
```
