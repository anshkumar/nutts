"""
Reconstruct audio from NeuCodec-based dataset using NeuCodec ONNX decoder.

This mirrors reconstruct_from_dataset.py for LongCat but assumes a single
NeuCodec FSQ code stream mapped into the LLM token space.
"""

import os
import glob
import random
from typing import List, Tuple

import numpy as np
import torch
import torchaudio
from datasets import load_from_disk
from transformers import AutoTokenizer

from neucodec.neucodec import NeuCodecOnnxDecoder


# Token constants (shared with dataset/inference)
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
    """
    Extract NeuCodec audio tokens from dataset input_ids.
    """
    try:
        start_idx = input_ids.index(START_OF_SPEECH)
        end_idx = input_ids.index(END_OF_SPEECH)
        audio_tokens = input_ids[start_idx + 1:end_idx]
        return audio_tokens
    except (ValueError, IndexError) as e:
        print(f"Error extracting audio tokens: {e}")
        return []


def tokens_to_fsq_codes(audio_tokens: List[int]) -> np.ndarray:
    """
    Convert NeuCodec audio tokens to FSQ code indices.
    """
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


def reconstruct_audio(
    dataset_path: str,
    decoder_repo: str,
    output_dir: str,
    num_samples: int = 5,
) -> None:
    """
    Reconstruct audio from NeuCodec dataset samples using ONNX decoder.
    """
    print("=" * 70)
    print("NeuCodec Audio Reconstruction from Dataset")
    print("=" * 70)

    os.makedirs(output_dir, exist_ok=True)
    print(f"Output directory: {output_dir}")

    print(f"\nLoading dataset from: {dataset_path}")
    dataset = load_from_disk(dataset_path)
    print(f"Dataset loaded: {len(dataset)} entries")

    print("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-3B")

    print(f"\nLoading NeuCodec ONNX decoder from: {decoder_repo}")
    decoder = NeuCodecOnnxDecoder.from_pretrained(decoder_repo)
    print("Decoder loaded successfully")

    random.seed(42)
    sample_indices = random.sample(range(len(dataset)), min(num_samples, len(dataset)))

    print(f"\n{'=' * 70}")
    print(f"Reconstructing {len(sample_indices)} audio samples")
    print(f"{'=' * 70}\n")

    for idx, sample_idx in enumerate(sample_indices):
        print(f"--- Sample {idx + 1}/{len(sample_indices)} (Dataset index: {sample_idx}) ---")

        entry = dataset[sample_idx]
        input_ids: List[int] = entry["input_ids"]

        # Extract text for metadata
        try:
            start_idx = input_ids.index(START_OF_HUMAN)
            end_idx = input_ids.index(END_OF_HUMAN)
            text_tokens = [t for t in input_ids[start_idx + 1:end_idx] if t != END_OF_TEXT]
            text = tokenizer.decode(text_tokens, skip_special_tokens=True)
            print(f"Text: {text[:100]}..." if len(text) > 100 else f"Text: {text}")
        except (ValueError, IndexError):
            text = "Unknown"
            print("Text: (could not extract)")

        audio_tokens = extract_audio_tokens(input_ids)
        if not audio_tokens:
            print("  ❌ Failed to extract audio tokens, skipping\n")
            continue

        print(f"Total tokens in sequence: {len(input_ids)}")
        print(f"Audio tokens extracted: {len(audio_tokens)}")

        fsq_codes = tokens_to_fsq_codes(audio_tokens)
        if fsq_codes.size == 0:
            print("  ❌ No valid FSQ codes, skipping\n")
            continue

        print(f"FSQ codes: {fsq_codes.shape}")
        print(f"FSQ code range: [{fsq_codes.min()}, {fsq_codes.max()}]")

        # Prepare input for ONNX decoder: [B, 1, F]
        fsq_batch = fsq_codes[np.newaxis, np.newaxis, :]

        try:
            print("Decoding audio...")
            audio_output = decoder.decode_code(fsq_batch)

            audio_tensor = torch.from_numpy(audio_output).squeeze(0)

            print(f"Audio reconstructed: {audio_tensor.shape}")
            duration = audio_tensor.shape[-1] / 24000
            print(f"Duration: {duration:.2f} seconds")

            output_filename = f"reconstructed_{sample_idx:04d}.wav"
            output_path = os.path.join(output_dir, output_filename)
            torchaudio.save(output_path, audio_tensor, 24000)
            print(f"✓ Saved: {output_path}")

            metadata_path = os.path.join(output_dir, f"reconstructed_{sample_idx:04d}.txt")
            with open(metadata_path, "w", encoding="utf-8") as f:
                f.write(f"Dataset Index: {sample_idx}\n")
                f.write(f"Text: {text}\n")
                f.write(f"Duration: {duration:.2f} seconds\n")
                f.write(f"Audio tokens: {len(audio_tokens)}\n")
                f.write(f"FSQ codes: {fsq_codes.shape}\n")

        except Exception as e:
            print(f"  ❌ Failed to decode audio: {e}\n")
            continue

        print()

    print(f"{'=' * 70}")
    print("RECONSTRUCTION COMPLETE")
    print(f"{'=' * 70}")
    print(f"Reconstructed audio saved to: {output_dir}")
    print(f"{'=' * 70}")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Reconstruct audio from NeuCodec dataset")
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="Path to NeuCodec dataset directory",
    )
    parser.add_argument(
        "--decoder_repo",
        type=str,
        default="neuphonic/neucodec-onnx-decoder",
        help="HuggingFace repo ID for NeuCodec ONNX decoder",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="reconstructed_audio_neucodec",
        help="Directory to save reconstructed audio",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=5,
        help="Number of samples to reconstruct",
    )

    args = parser.parse_args()

    # Backwards compatibility: allow passing local ONNX path instead of repo ID
    decoder_repo = args.decoder_repo
    if os.path.isdir("onnx") or os.path.isdir("onnx_models"):
        # If user passes a .onnx path via --decoder_repo, just use the HF helper anyway.
        # NeuCodecOnnxDecoder.from_pretrained expects a HF repo; for local .onnx use their export script.
        pass

    reconstruct_audio(
        dataset_path=args.dataset,
        decoder_repo=decoder_repo,
        output_dir=args.output_dir,
        num_samples=args.num_samples,
    )


if __name__ == "__main__":
    main()



