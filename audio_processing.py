import os
import fnmatch
import hashlib
import shutil
import librosa
import numpy as np
import soundfile as sf
from data_models import Video
from file_io import write_library
import config

def audio_directory_process(vids, videos):
    filesToProcess = []
    for vid in vids:
        path = vid
        pattern = "*.mp3" # This could be expanded to include *.wav etc.
        for filename in fnmatch.filter(os.listdir(path), pattern):
            filepath = os.path.join(path, filename)
            print(filepath)
            if os.path.isfile(filepath):
                filesToProcess.append(filepath)
    
    pattern = "*.wav" # Added wav pattern
    for vid in vids:
        path = vid
        for filename in fnmatch.filter(os.listdir(path), pattern):
            filepath = os.path.join(path, filename)
            print(filepath)
            if os.path.isfile(filepath):
                # Avoid duplicates if a file matches multiple patterns (e.g. if we add more specific ones)
                if filepath not in filesToProcess:
                    filesToProcess.append(filepath)

    print('Found', len(filesToProcess), 'wav or mp3 files')
    if len(filesToProcess) > 0:
        videos = audio_process(filesToProcess, videos)
    return videos

def audio_process(vids, videos):
    for vid_path in vids: # Renamed 'vid' to 'vid_path' for clarity as it's a file path
        print('------ process audio', vid_path)
        # extract file name
        audioname = os.path.basename(vid_path)
        audioname, _ = os.path.splitext(audioname)

        # generate a unique ID based on file path and name
        hash_object = hashlib.sha256(vid_path.encode())
        audioid = hash_object.hexdigest()
        # Prefix with audioname to keep it somewhat human-readable, ensure uniqueness with hash
        audioid = f"{audioname}_{audioid[:10]}" # Shortened hash for convenience

        # check if id already in db
        process_audio = True
        for video_obj in videos:
            if video_obj.id == audioid:
                print("already in db", vid_path)
                process_audio = False
                break
        
        current_file_to_process = vid_path

        # check if is mp3 and convert it to wav
        if vid_path.lower().endswith(".mp3"):
            # convert mp3 to wav and save it
            print('converting mp3 to wav:', vid_path)
            y, sr = librosa.load(path=vid_path, sr=None, mono=False)
            # Standardize path for processed files in library
            processed_path = os.path.join(config.LIBRARY_DIR, audioid + '.wav')
            # resample to 44100k if required
            if sr != 44100:
                print('converting audio file to 44100:', vid_path)
                # Ensure y is 2D for librosa.resample if it was mono and became 1D after load
                if y.ndim == 1:
                    y = np.expand_dims(y, axis=0) # Or handle mono vs stereo appropriately for your needs
                y = librosa.resample(y, orig_sr=sr, target_sr=44100)
            
            # sf.write expects data in shape (frames, channels) or (frames,) for mono
            # librosa.load with mono=False returns (channels, frames)
            # Transpose if necessary
            if y.ndim > 1 and y.shape[0] < y.shape[1]: # Heuristic for (channels, frames)
                 y_to_write = y.T
            else:
                 y_to_write = y # Already (frames, channels) or (frames,)
            sf.write(processed_path, y_to_write, 44100)
            current_file_to_process = processed_path # Update to the new path for Video object

        # check if is wav and copy it to local folder (if not already in the correct place)
        elif vid_path.lower().endswith(".wav"):
            # Standardize path for processed files in library
            processed_path = os.path.join(config.LIBRARY_DIR, audioid + '.wav')
            
            # If the source is not already the target destination
            if os.path.abspath(vid_path) != os.path.abspath(processed_path):
                y, sr = librosa.load(path=vid_path, sr=None, mono=False)
                if sr != 44100:
                    print('converting audio file to 44100:', vid_path)
                    if y.ndim == 1:
                         y = np.expand_dims(y, axis=0)
                    y = librosa.resample(y, orig_sr=sr, target_sr=44100)
                    
                    if y.ndim > 1 and y.shape[0] < y.shape[1]:
                         y_to_write = y.T
                    else:
                         y_to_write = y
                    sf.write(processed_path, y_to_write, 44100)
                else:
                    shutil.copy2(vid_path, processed_path)
            current_file_to_process = processed_path
        else:
            print(f"Unsupported file type: {vid_path}")
            continue # Skip to next file if not mp3 or wav

        # analyse videos and save to disk
        if process_audio:
            # Use current_file_to_process which points to the standardized .wav file in LIBRARY_DIR
            video = Video(audioname, '', current_file_to_process)
            video.id = audioid
            video.url = vid_path # Original path stored in URL
            videos.append(video)
            write_library(videos)
            print("Finished processing files:", len(videos))
            
    return videos
