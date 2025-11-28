"""
Create TTS dataset using pre-encoded NeuCodec dataset from HuggingFace.

This script loads the neuphonic/emilia-yodas-english-neucodec dataset which
already contains NeuCodec FSQ codes, and maps them to the LLM token space
for training.

Dataset: https://huggingface.co/datasets/neuphonic/emilia-yodas-english-neucodec
- 30M+ audio samples (78k+ hours)
- Already encoded with NeuCodec at 0.8kbps
- Each sample has: id, dnsmos, duration, phone_count, speaker, text, codes
"""

import os
import argparse
import json
import locale
from typing import Optional

import torch
from datasets import load_dataset, Dataset, Features, Sequence, Value
from transformers import AutoTokenizer
from tqdm import tqdm

# Ensure UTF-8 support
locale.getpreferredencoding = lambda: "UTF-8"


# Base configuration
OUTPUT_DIR = "neucodec_emilia_yodas_dataset"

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


def map_codes_to_llm_tokens(codes: list[int]) -> list[int]:
    """
    Map raw NeuCodec FSQ codes to LLM token space.
    
    Args:
        codes: List of raw NeuCodec codes (0 to 65535)
        
    Returns:
        List of LLM token IDs
    """
    mapped_codes = []
    for code in codes:
        code_int = int(code)
        # Clamp to valid range if needed
        if code_int < 0 or code_int >= NEUCODEC_CODEBOOK_SIZE:
            code_int = max(0, min(code_int, NEUCODEC_CODEBOOK_SIZE - 1))
        
        token_id = AUDIO_TOKENS_START + code_int
        mapped_codes.append(token_id)
    
    return mapped_codes


def process_sample(
    sample: dict,
    tokenizer,
    min_duration: float = 1.0,
    max_duration: float = 30.0,
    min_dnsmos: float = 2.5,
) -> Optional[dict]:
    """
    Process a single sample from the HuggingFace dataset.
    
    Args:
        sample: Dictionary containing id, dnsmos, duration, speaker, text, codes
        tokenizer: Text tokenizer
        min_duration: Minimum duration filter (seconds)
        max_duration: Maximum duration filter (seconds)
        min_dnsmos: Minimum DNSMOS score filter (audio quality)
        
    Returns:
        Processed entry dict or None if filtered out
    """
    try:
        # Apply filters
        duration = sample.get("duration", 0)
        dnsmos = sample.get("dnsmos", 0)
        
        if duration < min_duration or duration > max_duration:
            return None
        
        if dnsmos < min_dnsmos:
            return None
        
        # Get codes and text
        codes = sample.get("codes", [])
        text = sample.get("text", "")
        speaker = sample.get("speaker", "unknown_speaker")
        
        if not codes or not text:
            return None
        
        # Map codes to LLM token space
        audio_codes = map_codes_to_llm_tokens(codes)
        
        # Format text with speaker
        # Extract simpler speaker name if in format "EN_xxx_SPEAKER_00"
        if "_SPEAKER_" in speaker:
            # Use the full speaker ID for uniqueness
            speaker_name = speaker
        else:
            speaker_name = speaker
        
        text_prompt = f"English {speaker_name}: {text}"
        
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
            "input_ids": input_ids,
            "labels": input_ids,
            "attention_mask": attention_mask,
            "file_id": sample.get("_id", sample.get("id", "unknown")),
            "speaker": speaker_name,
            "duration": duration,
            "dnsmos": dnsmos,
        }
        
    except Exception as e:
        print(f"Error processing sample: {e}")
        return None


def main():
    parser = argparse.ArgumentParser(
        description="Create TTS dataset from pre-encoded NeuCodec HuggingFace dataset",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    
    parser.add_argument(
        "--output_dir",
        type=str,
        default=OUTPUT_DIR,
        help="Directory to save the dataset",
    )
    parser.add_argument(
        "--hf_dataset",
        type=str,
        default="neuphonic/emilia-yodas-english-neucodec",
        help="HuggingFace dataset name",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=None,
        help="Number of samples to process (None for all)",
    )
    parser.add_argument(
        "--min_duration",
        type=float,
        default=1.0,
        help="Minimum audio duration in seconds",
    )
    parser.add_argument(
        "--max_duration",
        type=float,
        default=30.0,
        help="Maximum audio duration in seconds",
    )
    parser.add_argument(
        "--min_dnsmos",
        type=float,
        default=2.5,
        help="Minimum DNSMOS score (audio quality filter, range 1-5)",
    )
    parser.add_argument(
        "--streaming",
        action="store_true",
        default=True,
        help="Use streaming mode for large datasets",
    )
    parser.add_argument(
        "--no_streaming",
        action="store_true",
        help="Disable streaming mode",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=10000,
        help="Batch size for saving intermediate results",
    )
    parser.add_argument(
        "--save_every",
        type=int,
        default=100000,
        help="Save checkpoint every N samples",
    )
    
    args = parser.parse_args()
    
    # Handle streaming flag
    use_streaming = args.streaming and not args.no_streaming
    
    print("=" * 70)
    print("NeuCodec Pre-Encoded Dataset Processing")
    print("=" * 70)
    print(f"HuggingFace dataset: {args.hf_dataset}")
    print(f"Output directory: {args.output_dir}")
    print(f"Streaming mode: {use_streaming}")
    print(f"Duration filter: {args.min_duration}s - {args.max_duration}s")
    print(f"DNSMOS filter: >= {args.min_dnsmos}")
    if args.num_samples:
        print(f"Max samples: {args.num_samples:,}")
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
    
    # Load HuggingFace dataset
    print(f"\nLoading dataset from HuggingFace: {args.hf_dataset}")
    print("This may take a moment for the initial setup...")
    
    dataset = load_dataset(
        args.hf_dataset,
        split="train",
        streaming=use_streaming,
    )
    
    print("✓ Dataset loaded successfully")
    
    # Process samples
    print("\nProcessing samples...")
    all_entries = []
    speakers_seen = set()
    
    processed_count = 0
    skipped_count = 0
    total_duration = 0.0
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    try:
        if use_streaming:
            # Streaming mode - process iteratively
            pbar = tqdm(dataset, desc="Processing", unit="samples")
            
            for sample in pbar:
                entry = process_sample(
                    sample,
                    tokenizer,
                    min_duration=args.min_duration,
                    max_duration=args.max_duration,
                    min_dnsmos=args.min_dnsmos,
                )
                
                if entry:
                    all_entries.append({
                        "input_ids": entry["input_ids"],
                        "labels": entry["labels"],
                        "attention_mask": entry["attention_mask"],
                    })
                    speakers_seen.add(entry["speaker"])
                    total_duration += entry["duration"]
                    processed_count += 1
                else:
                    skipped_count += 1
                
                # Update progress bar
                pbar.set_postfix({
                    "processed": processed_count,
                    "skipped": skipped_count,
                    "hours": f"{total_duration / 3600:.1f}h",
                })
                
                # Check if we've reached the sample limit
                if args.num_samples and processed_count >= args.num_samples:
                    print(f"\nReached sample limit: {args.num_samples:,}")
                    break
                
                # Save checkpoint
                if args.save_every and processed_count > 0 and processed_count % args.save_every == 0:
                    checkpoint_path = os.path.join(args.output_dir, f"checkpoint_{processed_count}")
                    print(f"\nSaving checkpoint at {processed_count:,} samples...")
                    save_dataset(all_entries, speakers_seen, processed_count, total_duration, checkpoint_path)
        
        else:
            # Non-streaming mode
            total_samples = len(dataset)
            print(f"Total samples in dataset: {total_samples:,}")
            
            for idx, sample in enumerate(tqdm(dataset, desc="Processing")):
                entry = process_sample(
                    sample,
                    tokenizer,
                    min_duration=args.min_duration,
                    max_duration=args.max_duration,
                    min_dnsmos=args.min_dnsmos,
                )
                
                if entry:
                    all_entries.append({
                        "input_ids": entry["input_ids"],
                        "labels": entry["labels"],
                        "attention_mask": entry["attention_mask"],
                    })
                    speakers_seen.add(entry["speaker"])
                    total_duration += entry["duration"]
                    processed_count += 1
                else:
                    skipped_count += 1
                
                if args.num_samples and processed_count >= args.num_samples:
                    break
    
    except KeyboardInterrupt:
        print("\n\nInterrupted by user. Saving current progress...")
    
    # Save final dataset
    print(f"\n{'=' * 70}")
    print("Saving final dataset...")
    save_dataset(all_entries, speakers_seen, processed_count, total_duration, args.output_dir)
    
    print(f"\n{'=' * 70}")
    print("DATASET CREATION COMPLETE")
    print(f"{'=' * 70}")
    print(f"Dataset saved to: {args.output_dir}")
    print(f"Total processed: {processed_count:,}")
    print(f"Total skipped: {skipped_count:,}")
    print(f"Total duration: {total_duration / 3600:.2f} hours")
    print(f"Unique speakers: {len(speakers_seen):,}")
    print("\n✓ Ready for NeuCodec-based training!")
    print(f"{'=' * 70}")


def save_dataset(entries: list, speakers: set, total_count: int, total_duration: float, output_dir: str):
    """Save dataset and metadata to disk."""
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Define features
    features = Features({
        "input_ids": Sequence(Value("int64")),
        "labels": Sequence(Value("int64")),
        "attention_mask": Sequence(Value("int64")),
    })
    
    # Create dataset
    combined_dataset = Dataset.from_list(entries, features=features)
    
    # Save metadata
    metadata = {
        "codec": "NeuCodec",
        "source": "neuphonic/emilia-yodas-english-neucodec",
        "codebook_size": NEUCODEC_CODEBOOK_SIZE,
        "total_examples": total_count,
        "total_duration_hours": total_duration / 3600,
        "num_speakers": len(speakers),
        "speakers_sample": list(speakers)[:100],  # Save sample of speaker IDs
        "token_mapping": {
            "AUDIO_TOKENS_START": AUDIO_TOKENS_START,
            "START_OF_SPEECH": START_OF_SPEECH,
            "END_OF_SPEECH": END_OF_SPEECH,
            "START_OF_HUMAN": START_OF_HUMAN,
            "END_OF_HUMAN": END_OF_HUMAN,
            "START_OF_AI": START_OF_AI,
            "END_OF_AI": END_OF_AI,
        },
    }
    
    with open(os.path.join(output_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    
    # Save dataset
    combined_dataset.save_to_disk(output_dir)
    
    print(f"✓ Saved {len(combined_dataset):,} examples to {output_dir}")


if __name__ == "__main__":
    main()

