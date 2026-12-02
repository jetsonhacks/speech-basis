"""PCM and WAV: the two forms audio takes here.

PCM is the samples alone: 16-bit signed integers, little-endian, one channel, at a known rate (16 kHz for
hearing, 24 kHz for speaking). WAV is the same samples with a header that says what they are, which is what a
speech server is sent.
"""

import io
import wave

HEARING_RATE = 16000  # what the microphone records and Silero and Parakeet hear: samples a second
SPEAKING_RATE = 24000  # what Phonon makes and the speaker plays


def wav_from_pcm(pcm: bytes, rate: int) -> bytes:
    """16-bit mono ``pcm`` at ``rate`` samples a second, as a WAV file."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(pcm)
    return buffer.getvalue()


def pcm_from_wav(data: bytes) -> bytes:
    """The samples of a WAV file, without its header."""
    with wave.open(io.BytesIO(data)) as wav:
        return wav.readframes(wav.getnframes())
