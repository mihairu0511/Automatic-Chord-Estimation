import json
import os

import librosa
import mirdata
import numpy as np
from mirdata.datasets.beatles import Track
from dataclasses import dataclass, asdict
import librosa.feature

from constants import ANNOTATIONS_PATH

DATASET = mirdata.initialize("beatles", data_home=ANNOTATIONS_PATH)

@dataclass
class BeatRecord:
    time_start: float | None = None
    time_end: float | None = None
    chord_label: str | None = None
    key_label: str | None = None
    section_label: str | None = None
    chroma: list[float] | None = None
    bass: int | None = None

@dataclass
class TrackRecord:
    id: str | None = None
    name: str | None = None
    data: list[BeatRecord] | None = None

@dataclass
class ProcessedDataset:
    tracks: list[TrackRecord]

class FeatureExtractor:
    def __init__(self, features: set = frozenset("chroma", ), hop_length: int = 512):
        self.funcs = {}

        self.hop_length = hop_length

    def __call__(self, record: TrackRecord, track: Track, *args, **kwargs):
        audio, sr = track.audio
        if len(audio.shape) > 1:
            audio = librosa.to_mono(audio)
        self.chroma(record, audio, sr)

    def chroma(self, record: TrackRecord, audio, sr):
        chroma = librosa.feature.chroma_cqt(y=audio, sr=sr, hop_length=self.hop_length)
        c_times = librosa.frames_to_time(np.arange(chroma.shape[1]), sr=sr, hop_length=self.hop_length)

        beats: list[BeatRecord] = record.data

        # print(chroma.shape)
        # print(c_times.shape)

        curr = []
        idx = 0
        beat = 0

        while idx < len(c_times):
            while idx < len(c_times) and c_times[idx] < beats[beat].time_end:
                curr.append(chroma[:, idx])
                idx += 1
            beats[beat].chroma = np.mean(curr, axis=0).tolist()
            curr = []
            beat += 1

class AnnotationExtractor:
    def __call__(self, record: TrackRecord, track: Track, *args, **kwargs):
        record.id = track.track_id
        record.name = track.title
        record.data = self.beat_sync_labels(track)

    @staticmethod
    def beat_sync_labels(track: Track) -> list[BeatRecord]:
        res = list()

        audio, sr = track.audio
        starts = list(track.beats.times)
        ends = list(track.beats.times[1:]) + [len(audio) / sr]

        c_intervals = track.chords.intervals
        c_labels = track.chords.labels

        k_intervals = track.key.intervals
        k_labels = track.key.keys

        s_intervals = track.sections.intervals
        s_labels = track.sections.labels

        curr_c = 0
        curr_k = 0
        curr_s = 0

        for start, end in zip(starts, ends):
            # print(end, start)
            # print((min(end, c_intervals[curr_c][1]), max(start, c_intervals[curr_c][0])))
            if curr_c < len(c_intervals) - 1 and (min(end, c_intervals[curr_c][1]) - max(start, c_intervals[curr_c][0])) / (end - start) < 0.5:
                curr_c += 1

            # print((min(end, k_intervals[curr_k][1]) - max(start, k_intervals[curr_k][0])))
            if curr_k < len(k_intervals) - 1 and (min(end, k_intervals[curr_k][1]) - max(start, k_intervals[curr_k][0])) / (end - start) < 0.5:
                curr_k += 1
            # print(curr_k)

            # print((min(end, s_intervals[curr_s][1]) - max(start, s_intervals[curr_s][0])))
            if curr_s < len(s_intervals) - 1 and (min(end, s_intervals[curr_s][1]) - max(start, s_intervals[curr_s][0])) / (end - start) < 0.5:
                curr_s += 1
            # print(curr_s)
            # print('---')

            res.append(BeatRecord(
                time_start=float(start),
                time_end=float(end),
                chord_label=c_labels[curr_c],
                key_label=k_labels[curr_k],
                section_label=s_labels[curr_s]
            ))

        return res


class PipelineOrchestrator:
    def __init__(self, dataset = DATASET):
        self.extractors = (AnnotationExtractor(), FeatureExtractor())
        self.dataset = dataset

    def __call__(self, *args, **kwargs):
        data = ProcessedDataset([])

        for tid in self.dataset.track_ids:
            try:
                track: Track = self.dataset.track(tid)
                print("Processing:", tid)
                curr = TrackRecord()
                for extract in self.extractors:
                    extract(curr, track)
                data.tracks.append(curr)
                print("Successfully processed", tid)
            except:
                print("FAILED TO PROCESS:", tid)

        res = asdict(data)['tracks']
        with open('data.json', 'w') as file:
            json.dump(res, file, indent=4)

pipeline = PipelineOrchestrator()

if __name__ == '__main__':
    pipeline()
    # dataset.download(['index'])
    # dataset.validate()
    # track = dataset.choice_track()
    # print(list((x, y) for x, y in zip(track.chords.labels, track.chords.intervals)))
    # print(track.beats.times)
    # print(dataset.choice_track().chords.labels)