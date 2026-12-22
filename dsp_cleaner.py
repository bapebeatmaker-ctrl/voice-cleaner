import numpy as np

def post_process(voice: np.ndarray, sr: int = 48000) -> np.ndarray:
    """
    Только лёгкая постобработка. НЕ делать спектральное вычитание шума.
    """
    x = voice.astype(np.float32).copy()
    
    # 1. Мягкий лимитер: true peak <= -1 dBTP
    peak = np.max(np.abs(x))
    if peak > 0.89:  # примерно -1 dBFS
        x = x * (0.89 / peak)
    
    # 2. Лёгкая компрессия: поднять тихие согласные на 2-3 дБ
    # Простая реализация: мягкое сжатие динамики
    threshold = 0.1
    ratio = 2.0
    above = np.abs(x) > threshold
    x[above] = np.sign(x[above]) * (
        threshold + (np.abs(x[above]) - threshold) / ratio
    )
    
    return x
