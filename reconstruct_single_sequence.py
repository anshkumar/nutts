"""
Reconstruct audio from a single NeuCodec token sequence.

Adapted from reconstruct_single_sequence.py for LongCat, but uses NeuCodec
FSQ codes and the NeuCodec ONNX decoder.
"""

from typing import List

import numpy as np
import torch
import torchaudio
from transformers import AutoTokenizer

from neucodec.neucodec import NeuCodecOnnxDecoder


# Token constants
TOKENISER_LENGTH = 128256
START_OF_TEXT = 128000
END_OF_TEXT = 128009
START_OF_SPEECH = TOKENISER_LENGTH + 1  # 128257
END_OF_SPEECH = TOKENISER_LENGTH + 2    # 128258
START_OF_HUMAN = TOKENISER_LENGTH + 3   # 128259
END_OF_HUMAN = TOKENISER_LENGTH + 4     # 128260
START_OF_AI = TOKENISER_LENGTH + 5      # 128261
END_OF_AI = TOKENISER_LENGTH + 6        # 128262
PAD_TOKEN = TOKENISER_LENGTH + 7        # 128263
AUDIO_TOKENS_START = TOKENISER_LENGTH + 10  # 128266

NEUCODEC_CODEBOOK_SIZE = 65536


def extract_audio_tokens(input_ids: List[int]) -> List[int]:
    """Extract NeuCodec audio tokens from input_ids."""
    try:
        start_idx = input_ids.index(START_OF_SPEECH)
        end_idx = input_ids.index(END_OF_SPEECH)
        audio_tokens = input_ids[start_idx + 1:end_idx]
        return audio_tokens
    except (ValueError, IndexError) as e:
        print(f"Error extracting audio tokens: {e}")
        return []


def tokens_to_fsq_codes(audio_tokens: List[int]) -> np.ndarray:
    """Convert NeuCodec audio tokens to FSQ code indices."""
    if not audio_tokens:
        return np.array([], dtype=np.int64)

    fsq_codes: List[int] = []
    for i, t in enumerate(audio_tokens):
        code = t - AUDIO_TOKENS_START
        if code < 0 or code >= NEUCODEC_CODEBOOK_SIZE:
            print(f"Warning: Invalid FSQ code {code} at position {i}")
            code = max(0, min(code, NEUCODEC_CODEBOOK_SIZE - 1))
        fsq_codes.append(code)

    return np.array(fsq_codes, dtype=np.int64)


def reconstruct_from_tokens(
    input_ids: List[int],
    decoder_repo: str = "neuphonic/neucodec-onnx-decoder",
    output_path: str = "reconstructed_single_neucodec.wav",
) -> None:
    """Reconstruct audio from NeuCodec token IDs."""
    print("=" * 70)
    print("NeuCodec Single Sequence Audio Reconstruction")
    print("=" * 70)

    # Tokenizer for text decoding
    print("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-3B")

    # Extract text for display
    try:
        start_idx = input_ids.index(START_OF_HUMAN)
        end_idx = input_ids.index(END_OF_HUMAN)
        text_tokens = [t for t in input_ids[start_idx + 1:end_idx] if t != END_OF_TEXT]
        text = tokenizer.decode(text_tokens, skip_special_tokens=True)
        print(f"\nText: {text}")
    except (ValueError, IndexError):
        text = "Unknown"
        print("\nText: (could not extract)")

    print(f"\nTotal tokens in sequence: {len(input_ids)}")
    audio_tokens = extract_audio_tokens(input_ids)
    if not audio_tokens:
        print("❌ Failed to extract audio tokens")
        return

    print(f"Audio tokens extracted: {len(audio_tokens)}")

    fsq_codes = tokens_to_fsq_codes(audio_tokens)
    if fsq_codes.size == 0:
        print("❌ No valid FSQ codes")
        return

    print(f"FSQ codes shape: {fsq_codes.shape}")
    print(f"FSQ code range: [{fsq_codes.min()}, {fsq_codes.max()}]")

    print("\nLoading NeuCodec ONNX decoder...")
    decoder = NeuCodecOnnxDecoder.from_pretrained(decoder_repo)
    print("Decoder loaded successfully")

    # Prepare inputs for decoder: [B, 1, F]
    fsq_batch = fsq_codes[np.newaxis, np.newaxis, :]

    try:
        print("\nDecoding audio...")
        audio_output = decoder.decode_code(fsq_batch)

        audio_tensor = torch.from_numpy(audio_output).squeeze(0)

        print(f"Audio reconstructed: {audio_tensor.shape}")
        duration = audio_tensor.shape[-1] / 24000
        print(f"Duration: {duration:.2f} seconds")

        torchaudio.save(output_path, audio_tensor, 24000)
        print(f"\n✓ Saved: {output_path}")

        print("\n" + "=" * 70)
        print("RECONSTRUCTION COMPLETE")
        print("=" * 70)

    except Exception as e:
        print(f"❌ Failed to decode audio: {e}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    # Example usage: you can replace this with your own token sequence
    example_input_ids: List[int] = []
    if not example_input_ids:
        print(
            "No example input_ids embedded. Import reconstruct_from_tokens from this module "
            "and pass your own NeuCodec token sequence."
        )
    else:
        reconstruct_from_tokens(example_input_ids)



