import numpy as np

def encode_lsb(audio_samples, message):
    msg_bin = ''.join(format(ord(c), '08b') for c in message)
    audio_int = (audio_samples * 32767).astype(np.int16)

    if len(msg_bin) > len(audio_int):
        raise ValueError("Message too long for this audio file!")
    for i, bit in enumerate(msg_bin):
        audio_int[i] = (audio_int[i] & ~1) | int(bit)

    encoded = (audio_int / 32767.0).astype(np.float32)
    return encoded, len(message)
