
NOTE_TO_INT = {
    'C': 0, 'C#': 1, 'Db': 1, 'D': 2, 'D#': 3, 'Eb': 3, 'E': 4,
    'F': 5, 'F#': 6, 'Gb': 6, 'G': 7, 'G#': 8, 'Ab': 8, 'A': 9, 'A#': 10, 'Bb': 10, 'B': 11
}

def parse_chord_label(label):
    if label == 'N': return 24
    if ':' in label:
        root_str, remainder = label.split(':', 1)
        quality_str = remainder.split('/')[0] 
    else:
        root_str = label.split('/')[0]
        quality_str = 'maj'

    if root_str not in NOTE_TO_INT: return None
    root_idx = NOTE_TO_INT[root_str]
    
    if 'min' in quality_str or 'dim' in quality_str:
        return root_idx + 12 
    else:
        return root_idx

def get_key_shift(key_label):
    root = key_label.split(':')[0] 
    if root in NOTE_TO_INT:
        return -NOTE_TO_INT[root]
    return 0