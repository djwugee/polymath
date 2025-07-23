#!/usr/bin/env python

import os
import pickle
import argparse

# Local module imports
from data_models import Video # Video class might be used for type hinting or if Video objects are instantiated directly.
from file_io import read_library, write_library
from video_processing import video_process
from audio_processing import audio_directory_process, audio_process
from feature_extraction import get_audio_features
from quantization import quantizeAudio
from search import get_nearest
import config

##########################################
################ POLYMATH ################
############## by samim.io ###############
##########################################

def print_header():
    """Prints the application header."""
    print("*****************************************************************************")
    print("*                             POLYMATH                                      *")
    print("*        Audio Processing, Analysis, and Music Discovery Tool             *")
    print("*****************************************************************************\n")

def setup_argument_parser():
    """Sets up and parses command-line arguments for Polymath."""
    parser = argparse.ArgumentParser(description='Polymath - Audio Processing, Analysis, and Discovery Tool')
    
    # Media addition and removal
    parser.add_argument('-a', '--add', 
                        help='Add new media. Accepts: YouTube ID(s), local audio file path(s), or directory path(s) containing audio files. Items should be comma-separated.', 
                        required=False)
    parser.add_argument('-r', '--remove', 
                        help='Remove an item from the library by its unique ID.', 
                        required=False)
    
    # Operations filtering
    parser.add_argument('-v', '--videos', 
                        help='Filter subsequent operations (feature extraction, quantization, search query) to a comma-separated subset of video IDs from the library. If not used, operations apply to all relevant items.', 
                        required=False)
    
    # Quantization parameters
    parser.add_argument('-q', '--quantize', 
                        help='Quantize audio. Accepts specific video ID(s) (comma-separated, stripped) or "all" for all items in the current selection.', 
                        required=False)
    parser.add_argument('-t', '--tempo', 
                        help='Target tempo in BPM for quantization. Also provides context BPM for searches if the query video lacks tempo or if --searchbpm is used generally.', 
                        type=float, default=120.0)
    parser.add_argument('-k', '--quantizekeepbpm', 
                        help='During quantization, maintain the original BPM of each audio file.', 
                        action="store_true", default=False)
    
    # Search parameters
    parser.add_argument('-s', '--search', 
                        help='Search for musically similar items, using a library item ID as the query.', 
                        required=False)
    parser.add_argument('-sa', '--searchamount', 
                        help='Number of related items to find in a sequential search.', 
                        type=int, default=10)
    parser.add_argument('-st', '--searchbpm', 
                        help='Factor BPM similarity into search criteria. Uses query video BPM or --tempo as context.', 
                        action="store_true", default=False)
    
    # Feature extraction options
    parser.add_argument('-m', '--midi', 
                        help='Enable MIDI file extraction during feature processing and quantization stages.', 
                        action="store_true", default=False)
    
    return parser.parse_args()

def load_and_filter_library(args, videos_list):
    """Loads and filters the video library based on command-line arguments."""
    if args.videos:
        filter_ids = {item.strip() for item in args.videos.split(',') if item.strip()}
        videos = [v for v in videos_list if v.id in filter_ids]
        print(f"Filtered library to {len(videos)} video(s): {', '.join(v.id for v in videos)}")
        return videos # Return the filtered list
    return videos_list # Return the original list if no filter applied

def handle_media_removals(args, videos_list):
    """Handles removing media from the library based on command-line arguments."""
    if args.remove:
        video_id_to_remove = args.remove.strip()
        original_count = len(videos_list)
        # Filter current working list
        videos_list = [v for v in videos_list if v.id != video_id_to_remove]
        # Persist removal to the main library file by re-writing the (potentially) larger original list
        if len(videos_list) < original_count: # Check if removal happened in current selection
            full_library = read_library() # Re-read full library for modification
            full_library_updated = [v_full for v_full in full_library if v_full.id != video_id_to_remove]
            if len(full_library_updated) < len(full_library): # If actually removed from full library
                 write_library(full_library_updated)
                 print(f"Video '{video_id_to_remove}' removed from library.")
            else:
                 # This case should ideally not be hit if -v filter is applied correctly before this
                 print(f"Video '{video_id_to_remove}' was not in the full library (or selection if -v was used).")
        else:
            print(f"Video '{video_id_to_remove}' not found in current selection for removal.")
    return videos_list

def ensure_directories_exist():
    """Ensures all necessary application directories defined in config exist."""
    print("Verifying and creating required directories...")
    for directory_path in (config.PROCESSED_DIR, config.LIBRARY_DIR, 
                           config.SEPARATED_DIR, config.SEPARATED_HTDEMUCS_DIR):
        os.makedirs(directory_path, exist_ok=True)
    print("All required directories are present.\n")

def process_media_additions(add_arg_value, current_videos_list):
    """Handles adding new media (YouTube, local files, directories) to the library."""
    if not add_arg_value:
        return current_videos_list # No action if --add is not provided or empty
        
    print(f"Processing media additions: '{add_arg_value}'")
    # Split and strip whitespace from each item
    paths_or_ids_to_add = [item.strip() for item in add_arg_value.split(',') if item.strip()]
    
    if not paths_or_ids_to_add: # If all items were empty or just whitespace
        print("No valid paths or IDs provided for addition.")
        return current_videos_list

    youtube_ids, local_audio_files, local_directories = [], [], []

    for item in paths_or_ids_to_add:
        if os.path.isdir(item):
            local_directories.append(item)
        elif os.path.isfile(item) and item.lower().endswith(('.wav', '.mp3')):
            local_audio_files.append(item)
        # Basic check for YouTube ID (11 chars, no slashes). This is a heuristic.
        elif len(item) == 11 and '/' not in item and '\\' not in item:
            youtube_ids.append(item)
        else:
            print(f"Warning: Item '{item}' skipped (not a recognized directory, supported audio file, or typical YouTube ID).")
            
    if local_directories:
        print(f'Processing audio director(y/ies): {local_directories}')
        current_videos_list = audio_directory_process(local_directories, current_videos_list)
    if local_audio_files:
        print(f'Processing local audio file(s): {local_audio_files}')
        current_videos_list = audio_process(local_audio_files, current_videos_list)
    if youtube_ids:
        print(f'Processing YouTube video ID(s): {youtube_ids}')
        current_videos_list = video_process(youtube_ids, current_videos_list)
        
    return current_videos_list

def ensure_and_extract_features(videos_list, args):
    """Ensures all videos in the list have features, extracting them if necessary."""
    print(f"\n--- Ensuring Audio Features for {len(videos_list)} video(s) in selection ---")
    for video_obj in videos_list:
        feature_file_path = os.path.join(config.LIBRARY_DIR, f"{video_obj.id}.a")
        features_available = False
        
        # Check if features are already loaded (e.g. if video_obj was just added and processed)
        if hasattr(video_obj, 'audio_features') and video_obj.audio_features:
             features_available = True
        elif os.path.isfile(feature_file_path): # Try loading from file
            try:
                with open(feature_file_path, "rb") as f:
                    video_obj.audio_features = pickle.load(f)
                features_available = True
            except Exception as e:
                print(f"Warning: Could not load feature file for {video_obj.id} ({feature_file_path}). Error: {e}. Will re-extract if possible.")
        
        if not features_available:
            if not hasattr(video_obj, 'audio') or not video_obj.audio or not os.path.isfile(video_obj.audio):
                print(f"Error: Cannot extract features for {video_obj.id}. Audio path '{getattr(video_obj, 'audio', 'N/A')}' invalid or missing.")
                video_obj.audio_features = {} 
                continue 
            print(f"Extracting features for {video_obj.id} (Source: {video_obj.audio})...")
            video_obj.audio_features = get_audio_features(
                file_path=video_obj.audio, file_id=video_obj.id, extract_midi_flag=args.midi
            )
            with open(feature_file_path, "wb") as f: # Save newly extracted features
                pickle.dump(video_obj.audio_features, f)
            print(f"Saved new features for {video_obj.id}.")

def perform_quantization(videos_list, args):
    """Performs quantization on the selected videos if args.quantize is set."""
    if args.quantize:
        print(f"\n--- Quantization Stage (Target BPM: {args.tempo}) ---")
        ids_for_quantization = {v.id for v in videos_list} if args.quantize.lower() == 'all' else {item.strip() for item in args.quantize.split(',')}
        
        for video_id_q in ids_for_quantization:
            target_video = next((v for v in videos_list if v.id == video_id_q), None)
            if target_video:
                if hasattr(target_video, 'audio_features') and target_video.audio_features and target_video.audio_features.get('tempo') is not None:
                    print(f"Quantizing: {target_video.id} ({target_video.name})")
                    quantizeAudio(vid=target_video, bpm=args.tempo, keepOriginalBpm=args.quantizekeepbpm, extractMidi_flag=args.midi)
                else:
                    print(f"Skipping quantization for '{video_id_q}': Audio features (esp. tempo) not available or incomplete.")
            else:
                print(f"Video ID '{video_id_q}' for quantization not found in current selection.")

def perform_search(videos_list, args):
    """Performs search operations if args.search is set."""
    if args.search:
        query_id = args.search.strip()
        print(f"\n--- Search Stage (Query ID: {query_id}) ---")
        query_video = next((v for v in videos_list if v.id == query_id), None)
        if query_video:
            if not hasattr(query_video, 'audio_features') or not query_video.audio_features or query_video.audio_features.get('tempo') is None:
                print(f"Search aborted: Query video '{query_video.id}' lacks complete audio features (esp. tempo).")
            else:
                search_context_bpm = query_video.audio_features.get('tempo', args.tempo) 
                print(f"Searching for {args.searchamount} items related to: {query_video.id} ('{query_video.name}')")
                print(f"  Query Details - Tempo: {query_video.audio_features.get('tempo',0):.2f} BPM, Key: {query_video.audio_features.get('key_dnn','N/A')}")
                print(f"  Search Context - Target BPM for comparison: {search_context_bpm:.2f}, Factor in BPM similarity: {args.searchbpm}")
                
                current_item_for_search = query_video
                # Filter the list of videos to search within to only those that have features.
                searchable_videos = [v for v in videos_list if hasattr(v, 'audio_features') and v.audio_features and v.audio_features.get('tempo') is not None]
                if not searchable_videos:
                     print("Error: No videos with required features available to conduct search.")
                else:
                    for i in range(args.searchamount):
                        print(f"\n  Search iteration {i + 1}/{args.searchamount}, finding neighbor for: {current_item_for_search.id}")
                        nearest_item = get_nearest(
                            query_video=current_item_for_search,
                            all_videos=searchable_videos, 
                            target_bpm=search_context_bpm,
                            search_for_bpm_match=args.searchbpm
                        )
                        if nearest_item and hasattr(nearest_item, 'id') and nearest_item.id:
                            print(f"    -> Found: {nearest_item.id} ('{nearest_item.name}')")
                            print(f"       Tempo: {nearest_item.audio_features.get('tempo',0):.2f} BPM, Key: {nearest_item.audio_features.get('key_dnn','N/A')}")
                            current_item_for_search = nearest_item
                        else:
                            print("    No further distinct related items found.")
                            break
        else:
            print(f"Search query video ID '{query_id}' not found in the current selection of videos.")

def main_orchestrator():
    """Main orchestration function for Polymath operations."""
    print_header()
    args = setup_argument_parser()
    ensure_directories_exist()

    videos = read_library()
    print(f"Loaded {len(videos)} items from library.")

    # Load and filter library
    videos = load_and_filter_library(args, videos)

    # Check if filtering was applied and resulted in an empty list
    if args.videos and not videos:
        print("No videos in current selection (after filtering) to process further. Exiting.")
        return

    # Handle media removal
    videos = handle_media_removals(args, videos)

    # Handle media additions. This modifies the 'videos' list for the current session.
    # The called functions (audio_process, etc.) handle write_library for new items.
    if args.add:
        videos = process_media_additions(args.add, videos)

    # Ensure and extract features
    ensure_and_extract_features(videos, args)

    # Perform quantization
    perform_quantization(videos, args)

    # Perform search
    perform_search(videos, args)

    print("\n--------------------------------- POLYMATH EXECUTION FINISHED ---------------------------------")

if __name__ == "__main__":
    main_orchestrator()
