"""
Create TTS dataset using NeuCodec audio codec (FSQ-based) for LLM training.

This is adapted from create_dataset_longcat.py but uses the NeuCodec encoder
to produce a single stream of FSQ codes, which are then mapped into the LLM
token space.
"""

import os
import argparse
import json
from pathlib import Path
from typing import Optional

import locale
import numpy as np
import torch
import torchaudio
from datasets import Dataset, Features, Sequence, Value
from transformers import AutoTokenizer

from neucodec.neucodec import NeuCodec

# Ensure UTF-8 support
locale.getpreferredencoding = lambda: "UTF-8"


# Base configuration
OUTPUT_DIR = "combined_tts_dataset_neucodec"

# Token constants (same scheme as LongCat so LLM formatting matches)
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

# NeuCodec token configuration
# NeuCodec uses FSQ with 16 bits per token (0.8 kbps at 50 tokens/sec),
# giving an effective codebook size of 2^16 = 65,536 codes.
NEUCODEC_CODEBOOK_SIZE = 65536
NUM_SPECIAL_TOKENS = 10  # same 10 special tokens as LongCat


def load_audio_with_neucodec(
    audio_path: str,
    neucodec_model: NeuCodec,
    normalize: bool = False,
) -> Optional[list]:
    """
    Load and tokenize audio using NeuCodec.

    Args:
        audio_path: Path to audio file
        neucodec_model: NeuCodec instance
        normalize: Whether to normalize audio before encoding

    Returns:
        List of NeuCodec audio tokens (mapped into LLM token ID space)
    """
    try:
        # Load audio
        if normalize:
            try:
                from pydub import AudioSegment
                import tempfile

                audio_segment = AudioSegment.from_file(audio_path)
                normalized_audio = audio_segment.normalize()
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
                    normalized_audio.export(temp_file.name, format="wav")
                    waveform, sample_rate = torchaudio.load(temp_file.name)
                    os.unlink(temp_file.name)
            except Exception as e:
                print(f"Warning: Failed to normalize {audio_path}, using original: {e}")
                waveform, sample_rate = torchaudio.load(audio_path)
        else:
            waveform, sample_rate = torchaudio.load(audio_path)

        # Convert to mono if needed
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)

        # NeuCodec expects 16 kHz input; resample if needed
        if sample_rate != 16_000:
            resampler = torchaudio.transforms.Resample(sample_rate, 16_000)
            waveform = resampler(waveform)
            sample_rate = 16_000

        # NeuCodec.encode_code will internally pad and handle shapes
        with torch.no_grad():
            fsq_codes = neucodec_model.encode_code(waveform.to(neucodec_model.device))

        # fsq_codes: [B, 1, F]
        fsq_np = fsq_codes.cpu().numpy()
        if fsq_np.ndim != 3 or fsq_np.shape[1] != 1:
            print(f"Error: Unexpected NeuCodec code shape {fsq_np.shape} for {audio_path}")
            return None

        codes_1d = fsq_np[0, 0]  # [F]

        # Map FSQ codes into LLM token range
        all_codes: list[int] = []
        for idx, code in enumerate(codes_1d):
            code_int = int(code)
            if code_int < 0 or code_int >= NEUCODEC_CODEBOOK_SIZE:
                print(
                    f"Warning: NeuCodec code out of range at frame {idx}: "
                    f"{code_int} (expected [0, {NEUCODEC_CODEBOOK_SIZE}))"
                )
                # Clamp to valid range
                code_int = max(0, min(code_int, NEUCODEC_CODEBOOK_SIZE - 1))

            token_id = AUDIO_TOKENS_START + code_int
            all_codes.append(token_id)

        return all_codes

    except Exception as e:
        print(f"Error processing {audio_path}: {e}")
        return None


def process_entry(
    file_id: str,
    text: str,
    audio_path: str,
    speaker_name: str,
    neucodec_model: NeuCodec,
    tokenizer,
    normalize: bool = False,
    language: Optional[str] = None,
):
    """
    Process a single audio-text pair with NeuCodec.

    Args:
        file_id: Unique identifier
        text: Text transcription
        audio_path: Path to audio file
        speaker_name: Speaker identifier
        neucodec_model: NeuCodec instance
        tokenizer: Text tokenizer
        normalize: Whether to normalize audio
        language: Language name (optional)
    """
    try:
        # Tokenize audio with NeuCodec
        audio_codes = load_audio_with_neucodec(audio_path, neucodec_model, normalize)
        if not audio_codes:
            return None

        # Format text with language and speaker
        if language:
            text_prompt = f"{language} {speaker_name}: {text}"
        else:
            text_prompt = f"{speaker_name}: {text}"

        # Tokenize text (adds BOS token when add_special_tokens=True)
        text_ids = tokenizer.encode(text_prompt, add_special_tokens=True)
        text_ids.append(END_OF_TEXT)

        # Create full input tokens
        input_ids = (
            [START_OF_HUMAN]
            + text_ids
            + [END_OF_HUMAN]
            + [START_OF_AI]
            + [START_OF_SPEECH]
            + audio_codes
            + [END_OF_SPEECH]
            + [END_OF_AI]
        )

        attention_mask = [1] * len(input_ids)

        return {
            "file_id": file_id,
            "source": speaker_name,
            "input_ids": input_ids,
            "labels": input_ids,
            "attention_mask": attention_mask,
            "original_text": text,
            "audio_path": audio_path,
        }

    except Exception as e:
        print(f"Error processing entry {file_id}: {e}")
        return None


def main():
    parser = argparse.ArgumentParser(
        description="Create TTS dataset using NeuCodec Audio Codec",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default=OUTPUT_DIR,
        help="Directory to save the dataset",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="datasets_config.yaml",
        help="Path to dataset configuration YAML file",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"],
        help="Device for NeuCodec model",
    )
    parser.add_argument(
        "--neucodec_repo",
        type=str,
        default="neuphonic/neucodec",
        help="HuggingFace repo ID for NeuCodec model",
    )

    args = parser.parse_args()

    print("=" * 70)
    print("NeuCodec Dataset Creation")
    print("=" * 70)
    print(f"Output directory: {args.output_dir}")
    print("=" * 70)

    # Initialize tokenizer
    print("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-3B")

    # Add NeuCodec custom tokens
    total_audio_tokens = NEUCODEC_CODEBOOK_SIZE
    number_add_tokens = NUM_SPECIAL_TOKENS + total_audio_tokens

    new_tokens = [f"<custom_token_{i}>" for i in range(0, number_add_tokens + 1)]
    num_added = tokenizer.add_tokens(new_tokens)
    print(f"✓ Added {num_added} NeuCodec custom tokens to tokenizer")
    print(f"✓ Total tokenizer vocabulary size: {len(tokenizer):,}")
    print("  Token breakdown:")
    print(f"    - Audio (NeuCodec FSQ): {NEUCODEC_CODEBOOK_SIZE:,} tokens")
    print(f"    - Special:              {NUM_SPECIAL_TOKENS} tokens")
    print(f"    - Total new:            {number_add_tokens:,} tokens")

    # Initialize NeuCodec encoder
    print("\nInitializing NeuCodec encoder...")
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    neucodec_model = NeuCodec.from_pretrained(args.neucodec_repo).to(device)
    neucodec_model.eval()
    print(f"✓ NeuCodec loaded from {args.neucodec_repo} on {device}")

    # Load dataset configuration
    import yaml

    print(f"\nLoading dataset configuration from: {args.config}")
    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    dataset_configs = config.get("datasets", [])
    print(f"Found {len(dataset_configs)} dataset configurations")

    all_entries = []

    for i, ds_config in enumerate(dataset_configs):
        dataset_path = ds_config.get("dataset_path")
        speaker_name = ds_config.get("speaker_name")
        num_samples = ds_config.get("num_samples")
        normalize = ds_config.get("normalize", False)
        language = ds_config.get("language")

        print(f"\n{'=' * 70}")
        print(f"Processing dataset {i + 1}/{len(dataset_configs)}: {speaker_name}")
        print(f"{'=' * 70}")

        if not os.path.exists(dataset_path):
            print(f"Warning: Dataset path does not exist: {dataset_path}")
            continue

        # Load dataset (CSV or JSONL)
        if dataset_path.endswith(".csv"):
            import pandas as pd

            df = pd.read_csv(dataset_path, on_bad_lines="skip", engine="python")

            # Standardize columns
            if "transcription" in df.columns:
                df["text"] = df["transcription"]
            if "audio" in df.columns:
                df["audio_path"] = df["audio"]
            if "audio_file" in df.columns:
                df["audio_path"] = df["audio_file"]

            # Sample if needed
            if num_samples and num_samples < len(df):
                df = df.sample(n=num_samples, random_state=42)

            print(f"Processing {len(df)} samples...")

            override_speaker_name = not bool(speaker_name)

            for idx, row in df.iterrows():
                if idx % 100 == 0:
                    print(f"  Progress: {idx}/{len(df)}")

                if override_speaker_name:
                    current_speaker_name = row.get("speaker_name", f"speaker_{idx}")
                else:
                    current_speaker_name = speaker_name

                entry = process_entry(
                    file_id=row.get("file_id", f"entry_{idx}"),
                    text=row["text"],
                    audio_path=row["audio_path"],
                    speaker_name=current_speaker_name,
                    neucodec_model=neucodec_model,
                    tokenizer=tokenizer,
                    normalize=normalize,
                    language=language,
                )

                if entry:
                    all_entries.append(entry)

        elif dataset_path.endswith(".json") or dataset_path.endswith(".jsonl"):
            entries = []
            with open(dataset_path, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        entry = json.loads(line.strip())
                        entries.append(entry)
                    except json.JSONDecodeError as e:
                        print(f"Error parsing JSON line: {e}")
                        continue

            if num_samples is not None:
                import random

                random.seed(42)
                entries = random.sample(entries, min(num_samples, len(entries)))

            print(f"Processing {len(entries)} samples...")

            override_speaker_name = not bool(speaker_name)

            for idx, entry_data in enumerate(entries):
                if idx % 100 == 0:
                    print(f"  Progress: {idx}/{len(entries)}")

                if "audio_filepath" not in entry_data or "text" not in entry_data:
                    print(f"Skipping entry {idx}: Missing required fields")
                    continue

                text = entry_data["text"]
                audio_path = entry_data["audio_filepath"]

                if override_speaker_name:
                    current_speaker_name = entry_data.get("speaker", f"speaker_{idx}")
                else:
                    current_speaker_name = speaker_name

                file_id = f"entry_{idx}"

                processed_entry = process_entry(
                    file_id=file_id,
                    text=text,
                    audio_path=audio_path,
                    speaker_name=current_speaker_name,
                    neucodec_model=neucodec_model,
                    tokenizer=tokenizer,
                    normalize=normalize,
                    language=language,
                )

                if processed_entry:
                    all_entries.append(processed_entry)

        else:
            print(f"Warning: Unsupported file format: {dataset_path}")
            continue

    # Create dataset
    print(f"\n{'=' * 70}")
    print("Creating final dataset...")
    print(f"Total entries: {len(all_entries)}")
    print(f"{'=' * 70}")

    speakers = list(set(entry["source"] for entry in all_entries))

    features = Features(
        {
            "input_ids": Sequence(Value("int64")),
            "labels": Sequence(Value("int64")),
            "attention_mask": Sequence(Value("int64")),
        }
    )

    minimal_entries = []
    for entry in all_entries:
        minimal_entries.append(
            {
                "input_ids": entry["input_ids"],
                "labels": entry["labels"],
                "attention_mask": entry["attention_mask"],
            }
        )

    combined_dataset = Dataset.from_list(minimal_entries, features=features)

    os.makedirs(args.output_dir, exist_ok=True)

    # Save metadata
    metadata = {
        "codec": "NeuCodec",
        "codebook_size": NEUCODEC_CODEBOOK_SIZE,
        "speakers": speakers,
        "total_examples": len(all_entries),
        "examples_by_speaker": {
            speaker: sum(1 for entry in all_entries if entry["source"] == speaker)
            for speaker in speakers
        },
    }

    with open(os.path.join(args.output_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    combined_dataset.save_to_disk(args.output_dir)

    print(f"\n{'=' * 70}")
    print("DATASET CREATION COMPLETE")
    print(f"{'=' * 70}")
    print(f"Dataset saved to: {args.output_dir}")
    print(f"Total examples: {len(combined_dataset)}")
    print(f"Speakers: {', '.join(speakers)}")
    print("\n✓ Ready for NeuCodec-based training!")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()



