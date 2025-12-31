# main_test.py
import json
import os
import numpy as np
import librosa
from src.hmm import HMMTrainer
from src.utils import parse_chord_label
from src.decoder import predict_sequence

AUDIO_ROOT = "./data/audio"
JSON_PATH = "./data/data.json"

def scan_audio_files(root_path):
    """Recursively maps song names to file paths."""
    print(f"Scanning {root_path} for audio files...")
    audio_map = {}
    for root, dirs, files in os.walk(root_path):
        for f in files:
            if f.lower().endswith(('.mp3', '.wav', '.flac', '.m4a')):
                base_name = os.path.splitext(f)[0]
                audio_map[base_name] = os.path.join(root, f)
    print(f"Found {len(audio_map)} audio files.")
    return audio_map

def main():
    with open(JSON_PATH, 'r') as f:
        all_songs = json.load(f)

    np.random.seed(3)
    indices = np.arange(len(all_songs))
    np.random.shuffle(indices)
    split_idx = int(len(all_songs) * 0.8)
    
    train_songs = [all_songs[i] for i in indices[:split_idx]]
    test_songs = [all_songs[i] for i in indices[split_idx:]]

    print("Training HMM")
    trainer = HMMTrainer()
    trainer.train(train_songs)

    print("Evaluating Audio")
    audio_map = scan_audio_files(AUDIO_ROOT)
    
    total_frames = 0
    correct_frames = 0
    songs_processed = 0

    for song in test_songs:
        filename = song['name']
        
        if filename not in audio_map:
            print(f"Skipping {filename} (Audio not found)")
            continue
            
        file_path = audio_map[filename]

        try:
            y, sr = librosa.load(file_path)
            C = librosa.feature.chroma_cqt(y=y, sr=sr)
        except Exception as e:
            print(f"Error loading {filename}: {e}")
            continue

        chroma_seq = []
        true_labels = []
        
        for seg in song['data']:
            start_frame = librosa.time_to_frames(seg['time_start'], sr=sr)
            end_frame = librosa.time_to_frames(seg['time_end'], sr=sr)
            if end_frame > C.shape[1]: end_frame = C.shape[1]
            if start_frame >= end_frame: continue
            seg_chroma = np.mean(C[:, start_frame:end_frame], axis=1)
            seg_chroma = np.log1p(100 * seg_chroma)
            chroma_seq.append(seg_chroma)
            lbl = parse_chord_label(seg['chord_label'])
            true_labels.append(lbl if lbl is not None else 24)

        if not chroma_seq: continue
        X = np.array(chroma_seq)

        pred_path = predict_sequence(X, trainer)

        matches = np.array(pred_path) == np.array(true_labels)
        correct_frames += np.sum(matches)
        total_frames += len(X)
        songs_processed += 1

    if total_frames > 0:
        print(f"Processed {songs_processed} songs.")
        print(f"Total Frames: {total_frames}")
        print(f"Final Accuracy: {(correct_frames/total_frames)*100:.2f}%")


if __name__ == "__main__":
    main()