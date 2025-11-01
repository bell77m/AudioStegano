import numpy as np

def decode_lsb(encoded_samples, msg_length):
    audio_int = (encoded_samples * 32767).astype(np.int16)
    bits = [str(audio_int[i] & 1) for i in range(msg_length * 8)]
    chars = [chr(int(''.join(bits[i:i+8]), 2)) for i in range(0, len(bits), 8)]
    return ''.join(chars)

