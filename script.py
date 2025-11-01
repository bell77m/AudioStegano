import numpy as np
import soundfile as sf
import scipy.io.wavfile as wav
import matplotlib.pyplot as plt
import librosa.display
import encode
import decode


input_file = str(input("Please Enter your audio file name: ")) + ".wav"
encoded_file = "encoded.wav"
decoded_file = "original.wav"


secret_message = str(input("Please Enter your Message: "))




audio, sr = sf.read(input_file)
fs = sr
print(sr)


# Convert to mono if stereo
if len(audio.shape) > 1:
    audio = np.mean(audio, axis=1)

audio = audio.flatten()
wav.write(decoded_file, fs, (audio * 32767).astype(np.int16))
print("Original audio saved as:", decoded_file)

# =========================
# ENCODE MESSAGE
# =========================
encoded_audio, msg_len = encode.encode_lsb(audio, secret_message)
wav.write(encoded_file, fs, (encoded_audio * 32767).astype(np.int16))
print(f"Encoded message '{secret_message}' into:", encoded_file)




# =========================
# PRINT DIFFERENCE VALUES
# =========================
bit_count = msg_len * 8
zoom_margin = 10  # show only first few samples around the message
print_count = bit_count + zoom_margin

diff = encoded_audio[:print_count] - audio[:print_count]
time = np.arange(print_count) / fs

print("\n=== SAMPLE DIFFERENCES (Original vs Encoded) ===")
print("Index | Time (s) | Original | Encoded | Diff | Encoded Bit")
print("-----------------------------------------------------------")

bit_array = []
for i in range(print_count):
    orig_val = (audio[i] * 32767).astype(np.int16)
    enc_val = (encoded_audio[i] * 32767).astype(np.int16)
    bit = enc_val & 1
    diff_val = enc_val - orig_val
    print(f"{i:5d} | {time[i]:8.6f} | {orig_val:8d} | {enc_val:8d} | {diff_val:5d} | {bit}")

# =========================
# DECODE MESSAGE
# =========================
decoded_message = decode.decode_lsb(encoded_audio, msg_len)
print("\nDecoded message:", decoded_message)


# =========================
# PLOT DECODED BITS
# =========================
decoded_bits = [str((encoded_audio[i] * 32767).astype(np.int16) & 1)
                for i in range(msg_len * 8)]
decoded_bits_int = np.array([int(b) for b in decoded_bits])

plt.figure(figsize=(10, 4))
plt.step(np.arange(len(decoded_bits_int)), decoded_bits_int, where='mid', color='crimson')
plt.ylim(-0.2, 1.2)
plt.title(f"Decoded Message Bits: '{decoded_message}'")
plt.xlabel("Bit Index")
plt.ylabel("Bit Value")
plt.grid(True)
plt.tight_layout()
plt.show()




# =========================
# PLOT WAVEFORMS (BEFORE & AFTER + MESSAGE REGION)
# =========================
plt.figure(figsize=(10, 6))

# --- Original audio ---
plt.subplot(2, 1, 1)
librosa.display.waveshow(audio, sr=fs, color='steelblue')
plt.title("Original Audio Waveform")
plt.ylabel("Amplitude")

# --- Encoded audio with message region ---
plt.subplot(2, 1, 2)
librosa.display.waveshow(encoded_audio, sr=fs, color='orange', alpha=0.7)
plt.title(f"Encoded Audio Waveform (Message: '{secret_message}')")
plt.ylabel("Amplitude")

# Highlight region of message bits (first msg_len * 8 samples)
bit_count = msg_len * 8
plt.axvspan(0, bit_count / fs, color='red', alpha=0.3, label='Encoded Message Region')

plt.legend()
plt.tight_layout()
plt.show()


# =========================
# ZOOM IN ON ENCODED MESSAGE REGION (TIME-BASED)
# =========================
bit_count = msg_len * 8          # total number of encoded bits
zoom_margin = 200                # extra samples for clarity
zoom_samples = bit_count + zoom_margin

# Convert sample indices to time (seconds)
time = np.arange(len(encoded_audio)) / fs

plt.figure(figsize=(12, 4))
plt.plot(time[:zoom_samples], audio[:zoom_samples], color='steelblue', alpha=0.6, label='Original Audio')
plt.plot(time[:zoom_samples], encoded_audio[:zoom_samples], color='orange', label='Encoded Audio')

# Highlight message region in time
encoded_duration = bit_count / fs
plt.axvspan(0, encoded_duration, color='red', alpha=0.2, label='Message Region')

plt.title(f"Zoomed-In Encoded Message Region (Time Domain) — '{secret_message}'")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.legend()
plt.grid(True, linestyle='--', alpha=0.4)
plt.tight_layout()
plt.show()


# =========================
# PLOT DIFFERENCE SIGNAL (TIME)
# =========================
diff = encoded_audio - audio
time = np.arange(len(diff)) / fs
bit_count = msg_len * 8
zoom_margin = 200
zoom_samples = bit_count + zoom_margin

plt.figure(figsize=(12, 4))
plt.plot(time[:zoom_samples], diff[:zoom_samples], color='crimson', linewidth=1.2)
plt.axhline(0, color='gray', linestyle='--', alpha=0.5)
plt.axvspan(0, bit_count / fs, color='red', alpha=0.15, label='Message Region')

plt.title(f"Difference Between Original and Encoded Audio (Message: '{secret_message}')")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude Difference")
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()
