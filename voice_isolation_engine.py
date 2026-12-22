from inworld import voice_isolation

# ПРАВИЛЬНО: офлайн-модель (лучшее качество)
offline = voice_isolation.VoiceIsolator("inworld/voice-isolator")

wav, sr = voice_isolation.load_audio(input_path)
voice = offline.isolate(wav, sr)
