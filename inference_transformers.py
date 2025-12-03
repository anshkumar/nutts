"""
NeuCodec TTS Inference using Transformers.

This is adapted from the LongCat inference_transformers.py script but uses
NeuCodec FSQ tokens and the NeuCodec ONNX decoder.
"""

import argparse
from typing import List

import numpy as np
import torch
import torchaudio
from transformers import AutoTokenizer, AutoModelForCausalLM

from neucodec import NeuCodecOnnxDecoder


# Token constants (same as LongCat so text / dialogue formatting is consistent)
TOKENISER_LENGTH = 128256
START_OF_TEXT = 128000
END_OF_TEXT = 128009
START_OF_SPEECH = TOKENISER_LENGTH + 1  # 128257
END_OF_SPEECH = TOKENISER_LENGTH + 2    # 128258
START_OF_HUMAN = TOKENISER_LENGTH + 3   # 128259
END_OF_HUMAN = TOKENISER_LENGTH + 4     # 128260
START_OF_AI = TOKENISER_LENGTH + 5      # 128261
END_OF_AI = TOKENISER_LENGTH + 6        # 128262
AUDIO_TOKENS_START = TOKENISER_LENGTH + 10  # 128266

# NeuCodec configuration
NEUCODEC_CODEBOOK_SIZE = 65536  # 16-bit FSQ codes


def detect_repetition_and_truncate(tokens: List[int], window_size: int = 4, threshold: int = 10) -> List[int]:
    """
    Detect excessive repetition and truncate.
    """
    if len(tokens) < window_size * 2:
        return tokens

    # Look for repeating patterns at the end
    for start in range(len(tokens) - window_size * threshold, max(0, len(tokens) - window_size * 50), -window_size):
        pattern = tokens[start:start + window_size]

        count = 0
        pos = start
        while pos + window_size <= len(tokens) and tokens[pos:pos + window_size] == pattern:
            count += 1
            pos += window_size

        if count >= threshold:
            print(f"⚠️  Detected {count} repetitions of pattern, truncating...")
            return tokens[:start + window_size]

    return tokens


def extract_audio_tokens(token_ids: List[int]) -> List[int]:
    """
    Extract audio tokens from generated token sequence.

    The model may generate either START_OF_SPEECH or START_OF_AI before audio tokens.
    """
    try:
        start_idx = None
        start_token_name = None

        if START_OF_SPEECH in token_ids:
            start_idx = token_ids.index(START_OF_SPEECH)
            start_token_name = "START_OF_SPEECH"
        elif START_OF_AI in token_ids:
            start_idx = token_ids.index(START_OF_AI)
            start_token_name = "START_OF_AI"
        else:
            print("Error: No start token found (neither START_OF_SPEECH nor START_OF_AI)")
            return []

        print(f"Found {start_token_name} at position {start_idx}")

        end_idx = None
        end_token_name = None

        # Look for end markers after the start position
        if END_OF_SPEECH in token_ids[start_idx:]:
            end_idx = start_idx + token_ids[start_idx:].index(END_OF_SPEECH)
            end_token_name = "END_OF_SPEECH"
        elif END_OF_AI in token_ids[start_idx:]:
            end_idx = start_idx + token_ids[start_idx:].index(END_OF_AI)
            end_token_name = "END_OF_AI"
        else:
            end_idx = len(token_ids)
            end_token_name = "end of sequence"

        print(f"Found {end_token_name} at position {end_idx}")

        audio_tokens = token_ids[start_idx + 1:end_idx]
        return audio_tokens

    except (ValueError, IndexError) as e:
        print(f"Error extracting audio tokens: {e}")
        return []


def tokens_to_fsq_codes(audio_tokens: List[int]) -> np.ndarray:
    """
    Convert NeuCodec audio tokens back to FSQ code indices.

    Dataset format:
      [START_OF_SPEECH] + [AUDIO_TOKENS_START + fsq_code_i] * T + [END_OF_SPEECH]
    """
    if not audio_tokens:
        return np.array([], dtype=np.int32)

    fsq_codes: List[int] = []
    for i, t in enumerate(audio_tokens):
        code = t - AUDIO_TOKENS_START
        if code < 0 or code >= NEUCODEC_CODEBOOK_SIZE:
            print(f"Warning: Invalid FSQ code {code} at position {i}")
            code = max(0, min(code, NEUCODEC_CODEBOOK_SIZE - 1))
        fsq_codes.append(code)

    return np.array(fsq_codes, dtype=np.int32)  # [F]


class NeuCodecTTS:
    """NeuCodec TTS using Transformers and NeuCodec ONNX decoder."""

    def __init__(
        self,
        model_path: str,
        decoder_repo: str,
        output_rate: int = 24000,
        device: str = "cuda",
    ):
        """
        Initialize NeuCodec TTS system.

        Args:
            model_path: Path to the language model (HuggingFace format)
            decoder_repo: HuggingFace repo ID for NeuCodec ONNX decoder
            output_rate: Output sample rate (NeuCodec is fixed at 24 kHz)
            device: Device for language model ("cuda" or "cpu")
        """
        print("Initializing NeuCodec TTS...")
        print(f"  Model:   {model_path}")
        print(f"  Decoder: {decoder_repo}")
        print(f"  Device:  {device}")

        self.device = device
        self.output_rate = output_rate

        # Tokenizer
        print("Loading tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-3B")

        # Language model
        print("Loading language model...")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            device_map=device,
            trust_remote_code=True,
        )
        self.model.eval()

        # Update EOS tokens to include end-of-speech markers
        if hasattr(self.model.config, "eos_token_id"):
            original_eos = self.model.config.eos_token_id
            custom_eos_tokens = [END_OF_SPEECH, END_OF_AI]

            if isinstance(original_eos, int):
                self.model.config.eos_token_id = [original_eos] + custom_eos_tokens
            elif isinstance(original_eos, list):
                eos_set = set(original_eos)
                for token in custom_eos_tokens:
                    if token not in eos_set:
                        original_eos.append(token)
                self.model.config.eos_token_id = original_eos

            print(f"Updated EOS tokens: {self.model.config.eos_token_id}")

        # NeuCodec ONNX decoder
        print("Loading NeuCodec ONNX decoder...")
        self.decoder = NeuCodecOnnxDecoder.from_pretrained(decoder_repo)
        print("✓ NeuCodec TTS initialized successfully!\n")

    def format_prompt(self, text: str, voice: str = "Speaker") -> List[int]:
        """
        Format the input text into the expected prompt format.

        Training format (NeuCodec dataset):
            [START_OF_HUMAN] + [BOS + 'voice: text' + END_OF_TEXT] + [END_OF_HUMAN]
            + [START_OF_AI] + [START_OF_SPEECH] + audio_tokens + [END_OF_SPEECH] + [END_OF_AI]

        Inference matches up to START_OF_AI, then the model generates the audio tokens.
        """
        text_with_voice = f"English {voice}: {text}"
        text_ids = self.tokenizer.encode(text_with_voice, add_special_tokens=True)
        text_ids.append(END_OF_TEXT)

        prompt_ids = (
            [START_OF_HUMAN]
            + text_ids
            + [END_OF_HUMAN]
            + [START_OF_AI]
        )
        return prompt_ids

    def generate(
        self,
        text: str,
        voice: str = "Speaker",
        temperature: float = 0.4,
        top_p: float = 0.9,
        top_k: int = 40,
        max_new_tokens: int = 2048,
        repetition_penalty: float = 1.1,
        debug: bool = False,
    ) -> List[int]:
        """
        Generate tokens (text + audio) from input text.
        """
        prompt_ids = self.format_prompt(text, voice)
        print(f"Generating speech for: '{text}'")
        print(f"Voice: {voice}")

        input_ids = torch.tensor([prompt_ids], dtype=torch.long).to(self.device)
        attention_mask = torch.ones_like(input_ids)
        print(f"Input tokens: {input_ids.shape[1]}")

        if debug:
            print(f"\nDEBUG - Prompt token IDs: {input_ids[0].tolist()}")

        with torch.no_grad():
            outputs = self.model.generate(
                input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id if self.tokenizer.pad_token_id else 128001,
            )

        generated_ids = outputs[0].cpu().tolist()
        new_tokens = generated_ids[input_ids.shape[1]:]

        print(f"Total output tokens: {len(generated_ids)}")
        print(f"Newly generated tokens: {len(new_tokens)}")

        if debug:
            print(f"\nDEBUG - First 50 generated tokens: {new_tokens[:50]}")
            print(f"DEBUG - Last 50 generated tokens: {new_tokens[-50:]}")

        return generated_ids

    def synthesize(
        self,
        text: str,
        voice: str = "Speaker",
        temperature: float = 0.4,
        top_p: float = 0.9,
        top_k: int = 40,
        max_new_tokens: int = 2048,
        repetition_penalty: float = 1.1,
        debug: bool = False,
    ) -> np.ndarray:
        """
        End-to-end text-to-speech using NeuCodec.

        Returns:
            Audio array [1, T_audio] at 24 kHz.
        """
        generated_ids = self.generate(
            text=text,
            voice=voice,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            max_new_tokens=max_new_tokens,
            repetition_penalty=repetition_penalty,
            debug=debug,
        )

        print("Extracting audio tokens...")
        audio_tokens = extract_audio_tokens(generated_ids)
        if not audio_tokens:
            print("Error: No audio tokens found in generated sequence")
            if debug:
                print(f"DEBUG - Full token sequence: {generated_ids}")
            return None

        print(f"Audio tokens (raw): {len(audio_tokens)}")

        # Remove potential repetition loops
        audio_tokens = detect_repetition_and_truncate(audio_tokens, window_size=4, threshold=10)
        print(f"Audio tokens (cleaned): {len(audio_tokens)}")

        if debug:
            print(f"DEBUG - First 20 audio tokens: {audio_tokens[:20]}")
            print(f"DEBUG - Last 20 audio tokens: {audio_tokens[-20:]}")

        # Convert tokens to FSQ code indices
        print("Converting tokens to NeuCodec FSQ codes...")
        fsq_codes = tokens_to_fsq_codes(audio_tokens)
        if fsq_codes.size == 0:
            print("Error: No valid FSQ codes produced")
            return None

        # Add batch and channel dimensions: [B, 1, F]
        fsq_codes_batch = fsq_codes[np.newaxis, np.newaxis, :]

        # Decode to audio
        print("Decoding audio with NeuCodec ONNX decoder...")
        audio = self.decoder.decode_code(fsq_codes_batch)

        duration = audio.shape[-1] / self.output_rate
        print(f"✓ Audio generated: {audio.shape}, duration: {duration:.2f}s")

        return audio

    def synthesize_to_file(
        self,
        text: str,
        output_path: str,
        voice: str = "Speaker",
        temperature: float = 0.4,
        top_p: float = 0.9,
        top_k: int = 40,
        max_new_tokens: int = 2048,
        repetition_penalty: float = 1.1,
        debug: bool = False,
    ):
        """
        Synthesize speech and save to a WAV file.
        """
        audio = self.synthesize(
            text=text,
            voice=voice,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            max_new_tokens=max_new_tokens,
            repetition_penalty=repetition_penalty,
            debug=debug,
        )

        if audio is None:
            print("Error: Failed to synthesize audio")
            return False

        audio_tensor = torch.from_numpy(audio).squeeze(0)
        torchaudio.save(output_path, audio_tensor, self.output_rate)
        print(f"✓ Saved audio to: {output_path}")
        return True


def main():
    parser = argparse.ArgumentParser(
        description="NeuCodec TTS Inference using Transformers",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to language model (HuggingFace format)",
    )
    parser.add_argument(
        "--decoder_repo",
        type=str,
        default="neuphonic/neucodec-onnx-decoder",
        help="HuggingFace repo ID for NeuCodec ONNX decoder",
    )
    parser.add_argument(
        "--text",
        type=str,
        required=True,
        help="Text to convert to speech",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="output_neucodec.wav",
        help="Output audio file path",
    )
    parser.add_argument(
        "--voice",
        type=str,
        default="Speaker",
        help="Voice ID (used as a prefix in the text prompt)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.4,
        help="Sampling temperature",
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=0.9,
        help="Top-p (nucleus) sampling parameter",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=40,
        help="Top-k sampling parameter",
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=1024,
        help="Maximum number of tokens to generate",
    )
    parser.add_argument(
        "--repetition_penalty",
        type=float,
        default=1.2,
        help="Repetition penalty",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"],
        help="Device for language model",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug output",
    )

    args = parser.parse_args()

    print("=" * 70)
    print("NeuCodec TTS - Transformers Inference")
    print("=" * 70 + "\n")

    tts = NeuCodecTTS(
        model_path=args.model,
        decoder_repo=args.decoder_repo,
        output_rate=24000,
        device=args.device,
    )

    print("=" * 70)
    print("Starting synthesis...")
    print("=" * 70 + "\n")

    success = tts.synthesize_to_file(
        text=args.text,
        output_path=args.output,
        voice=args.voice,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        max_new_tokens=args.max_tokens,
        repetition_penalty=args.repetition_penalty,
        debug=args.debug,
    )

    if success:
        print("\n" + "=" * 70)
        print("✓ SUCCESS!")
        print("=" * 70)
        print(f"Audio saved to: {args.output}")
    else:
        print("\n" + "=" * 70)
        print("✗ FAILED")
        print("=" * 70)


if __name__ == "__main__":
    main()



