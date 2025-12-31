import os
from pathlib import Path
from soundfile import read, write

def flac_wav_mir(in_dir: str, out_dir: str):
    """

    :param in_dir:
    :param out_dir:
    """
    for album in os.listdir(in_dir):
        in_path = os.path.join(in_dir, album)
        if not os.path.isdir(in_path):
            continue
        out_path = os.path.join(out_dir, album)
        os.mkdir(out_path)
        for song in os.listdir(in_path):
            s = Path(os.path.join(in_path, song))
            if s.suffix != '.flac':
                continue
            out = song.removesuffix(' - The Beatles.flac').replace(' ', '_') + '.wav'
            out = out[:2] + '_-' + out[3:]
            if album[:4] == '10CD':
                out = album[2:5] + '_-_' + out
            print(os.path.join(out_path, out))
            data, sr = read(s)

            write(os.path.join(out_path, out), data, sr)
            # print(data)
            # print(out)


if __name__ == '__main__':
    flac_wav_mir('../resources/raw', '../resources/mirdata/audio')