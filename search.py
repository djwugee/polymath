# Manages the search functionality and its state.

previous_list = []

def get_nearest(query_video, all_videos, target_bpm, search_for_bpm_match):
    """
    Finds the video in all_videos that is musically nearest to query_video.
    Avoids recommending videos that are in previous_list.

    Args:
        query_video: The Video object to find neighbors for.
        all_videos: A list of Video objects to search within.
        target_bpm: The target BPM for comparison (can be from query_video or external).
        search_for_bpm_match: Boolean, if True, BPM similarity is a primary factor.

    Returns:
        The nearest Video object, or an empty dict if no suitable video is found.
    """
    global previous_list
    
    nearest_match = {}
    smallest_diff_pitch = float('inf') # Smallest difference in pitch (frequency)
    smallest_diff_bpm = float('inf')   # Smallest difference in BPM
    # smallest_diff_timbre = float('inf') # Timbre comparison was commented out/not fully used
    # smallest_diff_intensity = float('inf') # Intensity comparison was commented out/not fully used

    if not hasattr(query_video, 'audio_features') or not query_video.audio_features:
        print(f"Warning: Query video {query_video.id} has no audio features. Cannot search.")
        return nearest_match # Return empty if query has no features

    query_freq = query_video.audio_features.get('frequency_avg_dnn', 0) # Using 'frequency_avg_dnn' as per latest features
    # query_timbre = query_video.audio_features.get('timbre', 0)
    # query_intensity = query_video.audio_features.get('intensity', 0)

    for video_candidate in all_videos:
        if video_candidate.id == query_video.id:
            continue # Skip self
        
        if not hasattr(video_candidate, 'audio_features') or not video_candidate.audio_features:
            # print(f"Warning: Candidate video {video_candidate.id} has no audio features. Skipping.")
            continue # Skip candidates with no features

        if video_candidate.id in previous_list:
            continue # Skip already recommended

        candidate_freq = video_candidate.audio_features.get('frequency_avg_dnn', 0)
        candidate_bpm = video_candidate.audio_features.get('tempo', 0)
        # candidate_timbre = video_candidate.audio_features.get('timbre', 0)
        # candidate_intensity = video_candidate.audio_features.get('intensity', 0)

        # Pitch difference (absolute frequency difference)
        current_diff_pitch = abs(query_freq - candidate_freq)
        # BPM difference
        current_diff_bpm = abs(target_bpm - candidate_bpm) # Compare with target_bpm
        # current_diff_timbre = abs(query_timbre - candidate_timbre)
        # current_diff_intensity = abs(query_intensity - candidate_intensity)
        
        if search_for_bpm_match:
            # Prioritize BPM match, then pitch.
            # This logic can be tuned: e.g., weighted sum, or stricter hierarchy.
            if current_diff_bpm < smallest_diff_bpm:
                smallest_diff_bpm = current_diff_bpm
                smallest_diff_pitch = current_diff_pitch 
                nearest_match = video_candidate
            elif current_diff_bpm == smallest_diff_bpm: # If BPM diff is same, check pitch
                if current_diff_pitch < smallest_diff_pitch:
                    smallest_diff_pitch = current_diff_pitch
                    nearest_match = video_candidate
        else: # If not searching for BPM, only pitch matters (as per original logic)
            if current_diff_pitch < smallest_diff_pitch:
                smallest_diff_pitch = current_diff_pitch
                # Keep track of BPM diff anyway for tie-breaking or just info
                smallest_diff_bpm = current_diff_bpm 
                nearest_match = video_candidate
                
    if nearest_match: # Check if a match was found
        previous_list.append(nearest_match.id)
        # Manage the size of previous_list
        # If previous_list includes all other videos, it means we've cycled through all options.
        # The original code pops if len(previous_list) >= len(all_videos)-1.
        # This means if there are 10 videos (1 query + 9 others), once previous_list has 9 IDs, it pops.
        # This allows the first one to be recommended again if search continues.
        # Max size of previous_list should be len(all_videos) - 1 (excluding query video)
        # or simply len(all_videos) if the query video ID is also filtered out from being added.
        # Since query.id is not added, max size is effectively number of candidates.
        if len(all_videos) > 1 and len(previous_list) >= (len(all_videos) -1) : # -1 because query video is not added
             previous_list.pop(0)
    
    return nearest_match
