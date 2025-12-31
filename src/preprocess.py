from enum import Enum
from dataclasses import dataclass

class Vocab(Enum):
    ROOT = 1
    TRIAD = 2
    SEV = 3
    TRIAD_INV = 4
    SEV_INV = 5

class Note(Enum):
    N = ""
    C = "C"
    C_S = "C#"
    D = "D"
    D_S = "D#"
    E = "E"
    F = "F"
    F_S = "F#"
    G = "G"
    G_S = "G#"
    A = "A"
    A_S = "A#"
    B = "B"

class Quality(Enum):
    N = "N"
    MAJ = ""
    MIN = "m"
    MAJ7 = "M7"
    MIN7 = "m7"
    DOM7 = "7"

@dataclass(frozen=True)
class Chord:
    root: Note = Note.N
    quality: Quality = Quality.N
    bass: Note = Note.N


@dataclass(frozen=True)
class DataConfig:
    sr: int = 22050
    hop: int = 512
    vocab: Vocab = Vocab.TRIAD



DEFAULT_CONFIG = DataConfig(vocab=Vocab.TRIAD)

class DataProcessor:
    config: DataConfig
    def __init__(self, config: DataConfig = DEFAULT_CONFIG):
        self.config = config

