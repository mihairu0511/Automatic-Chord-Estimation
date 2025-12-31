# src/decoder.py
import numpy as np
from scipy.stats import multivariate_normal

def estimate_key(chroma_vectors):
    profile = np.mean(chroma_vectors, axis=0)
    major = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
    minor = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
    
    best_score, best_key = -np.inf, 0
    for i in range(12):
        s = np.corrcoef(profile, np.roll(major, i))[0, 1]
        if s > best_score: best_score, best_key = s, i
        s = np.corrcoef(profile, np.roll(minor, i))[0, 1]
        if s > best_score: best_score, best_key = s, i + 12
    return best_key

def get_rotated_transition(universal_matrix, key_idx):
    shift = key_idx % 12
    target = np.zeros_like(universal_matrix)
    for r in range(24):
        for c in range(24):
            src_r = ((r - shift) % 12) + (12 if r >= 12 else 0)
            src_c = ((c - shift) % 12) + (12 if c >= 12 else 0)
            target[r, c] = universal_matrix[src_r, src_c]
    target[24, :] = universal_matrix[24, :]
    target[:, 24] = universal_matrix[:, 24]
    target[24, 24] = universal_matrix[24, 24]
    return target

def viterbi(log_start, log_trans, log_emission):
    """Finds best path."""
    T, N = log_emission.shape
    path_log = np.zeros((T, N))
    backpointers = np.zeros((T, N), dtype=int)
    path_log[0] = log_start + log_emission[0]
    
    for t in range(1, T):
        probs = path_log[t-1][:, None] + log_trans
        path_log[t] = np.max(probs, axis=0) + log_emission[t]
        backpointers[t] = np.argmax(probs, axis=0)
        
    best_path = [np.argmax(path_log[-1])]
    for t in range(T-1, 0, -1):
        best_path.insert(0, backpointers[t, best_path[0]])
    return best_path

def predict_sequence(X, trainer):
    key_idx = estimate_key(X)
    song_trans = get_rotated_transition(trainer.transmat_, key_idx)
    epsilon = 1e-9
    log_trans = np.log(song_trans / song_trans.sum(axis=1, keepdims=True) + epsilon)
    log_start = np.log(trainer.startprob_ + epsilon)
    log_emission = np.zeros((len(X), 25))
    for s in range(25):
        cov = trainer.covars_[s] + np.eye(12) * 0.001
        try:
            log_emission[:, s] = multivariate_normal.logpdf(X, mean=trainer.means_[s], cov=cov)
        except:
            log_emission[:, s] = -1000
            
    return viterbi(log_start, log_trans, log_emission)