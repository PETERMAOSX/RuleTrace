import json, numpy as np, librosa
j = json.load(open("outputs/s1/audio_align.json"))
vs = sorted(j["videos"], key=lambda r: -r["offset_sec"])
for r in vs[:6] + vs[-2:]:
    y, sr = librosa.load(f"outputs/s1/wav/{r['video']}.wav", sr=22050)
    rms = librosa.feature.rms(y=y, hop_length=512)[0]
    t = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=512)
    db = 20 * np.log10(rms + 1e-6)
    prof = [int(round(db[(t >= s) & (t < s + 1)].mean())) for s in range(0, int(max(r["offset_sec"], 0)) + 3)]
    end = [int(round(db[(t >= s) & (t < s + 1)].mean())) for s in range(int(t[-1]) - 4, int(t[-1]) + 1)]
    print(r["video"], "off", r["offset_sec"], "dur", r["duration"], "end_in_ref", round(r["duration"] - r["offset_sec"], 2))
    print("   start dB/s", prof, "  end dB/s", end)
