import numpy as np
import json
from collections import defaultdict
from src.utils import parse_chord_label, get_key_shift

class HMMTrainer:
    def __init__(self):
        self.n_states = 25
        self.transition_counts = np.zeros((25, 25))
        self.start_counts = np.zeros(25)
        self.emission_data = defaultdict(list) 

    def train(self, songs_list):
        print(f"Training on {len(songs_list)} songs...")
        for song in songs_list:
            self.process_song(song)
        return self.finalize_parameters()

    def process_song(self, song_obj):
        prev_state = None
        for i, segment in enumerate(song_obj['data']):
            chord_idx = parse_chord_label(segment['chord_label'])
            if chord_idx is None: continue 
            
            # Robustness Check
            c = segment.get('chroma')
            if c is None or not isinstance(c, list) or len(c) != 12: continue
            try:
                chroma_vector = np.array(c, dtype=float)
            except: continue
            
            # LOG COMPRESSION (Crucial)
            chroma_vector = np.log1p(100 * chroma_vector)
            
            # Emissions (Absolute)
            self.emission_data[chord_idx].append(chroma_vector)

            # Transitions (Relative)
            key_label = segment.get('key_label', 'C') 
            key_shift = get_key_shift(key_label)

            if chord_idx == 24: rel_idx = 24
            else:
                rel_root = ((chord_idx % 12) + key_shift) % 12
                rel_idx = rel_root + (12 if chord_idx >= 12 else 0)

            if i == 0: self.start_counts[rel_idx] += 1
            elif prev_state is not None: self.transition_counts[prev_state, rel_idx] += 1
            prev_state = rel_idx

    def finalize_parameters(self):
        A = self.transition_counts + 1
        self.transmat_ = A / A.sum(axis=1, keepdims=True)
        self.startprob_ = (self.start_counts + 1) / (self.start_counts.sum() + 25)

        self.means_ = np.zeros((25, 12))
        self.covars_ = np.zeros((25, 12, 12))
        
        for s in range(25):
            data = np.array(self.emission_data[s])
            if len(data) > 1:
                self.means_[s] = np.mean(data, axis=0)
                # Diagonal covariance is safer for small data
                self.covars_[s] = np.cov(data, rowvar=False) + np.eye(12) * 0.01
            else:
                self.means_[s] = np.ones(12) * 0.1
                self.covars_[s] = np.eye(12)
        return self.transmat_, self.means_, self.covars_