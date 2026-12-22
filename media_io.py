import torchaudio

def prepare_audio(path):
    wav, sr = torchaudio.load(path)
    # 1. В моно
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    # 2. Ресемплинг в 48 кГц
    if sr != 48000:
        wav = torchaudio.transforms.Resample(sr, 48000)(wav)
    # 3. float32
    wav = wav.squeeze(0).float()
    return wav, 48000
