from datasets import load_from_disk
from transformers import (
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    AutoTokenizer,
    TrainerCallback,
)
import yaml
import wandb
import os
import torch
import torch.distributed as dist
import logging
from datetime import timedelta
import glob

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# NCCL / CUDA environment tuning
os.environ["NCCL_DEBUG"] = "INFO"
os.environ["NCCL_IB_TIMEOUT"] = "23"
os.environ["NCCL_P2P_DISABLE"] = "1"
os.environ["NCCL_BLOCKING_WAIT"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True,max_split_size_mb:512"


def find_latest_valid_checkpoint(output_dir: str):
    """Finds the latest valid checkpoint in a directory."""
    checkpoint_dirs = glob.glob(os.path.join(output_dir, "checkpoint-*"))
    checkpoint_dirs = [d for d in checkpoint_dirs if os.path.isdir(d)]

    if not checkpoint_dirs:
        return None

    checkpoint_dirs.sort(key=lambda x: int(x.split("-")[-1]), reverse=True)

    for checkpoint in checkpoint_dirs:
        if os.path.exists(os.path.join(checkpoint, "trainer_state.json")):
            return checkpoint
    return None


config_file = "config.yaml"
with open(config_file, "r") as file:
    config = yaml.safe_load(file)

dsn = config["TTS_dataset"]

model_name = config["model_name"]
run_name = config["run_name"]
project_name = config["project_name"]
base_repo_id = config["save_folder"]
epochs = config["epochs"]
batch_size = config["batch_size"]
save_steps = config["save_steps"]
save_total_limit = config["save_total_limit"]
pad_token = config["pad_token"]
number_processes = config["number_processes"]
learning_rate = config["learning_rate"]
lr_scheduler_type = config["lr_scheduler_type"]
resume_from_checkpoint = config.get("resume_from_checkpoint", False)

# NeuCodec token configuration
add_custom_tokens = config.get("add_custom_tokens", False)
base_llama_tokenizer = config.get("base_llama_tokenizer", "meta-llama/Llama-3.2-3B")

# Distributed setup
is_distributed = int(os.environ.get("WORLD_SIZE", 1)) > 1
local_rank = int(os.environ.get("LOCAL_RANK", 0))

print(f"Distributed training: {is_distributed}")
print(f"Local rank: {local_rank}")
print(f"CUDA devices available: {torch.cuda.device_count()}")
print(f"Current CUDA device: {torch.cuda.current_device()}")

if is_distributed:
    dist.init_process_group(backend="nccl", timeout=timedelta(seconds=180))
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)
else:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

print(f"Loading tokenizer for model: {model_name}")

# Optionally replace tokenizer with a clean base LLaMA tokenizer
if add_custom_tokens:
    print(f"  ⚠️ Loading clean tokenizer from {base_llama_tokenizer}")
    print(f"  This will discard any custom tokens from {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(base_llama_tokenizer)
    print(f"  Base tokenizer loaded with {len(tokenizer):,} tokens")
else:
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    print(f"  Loaded tokenizer with {len(tokenizer):,} tokens")

# Ensure padding token
if tokenizer.pad_token is None:
    tokenizer.pad_token_id = pad_token
    print(f"Set pad_token_id to {pad_token}")
else:
    print(f"Using existing pad_token_id: {tokenizer.pad_token_id}")

# Add NeuCodec custom tokens if enabled
if add_custom_tokens:
    print(f"\n{'=' * 70}")
    print("Configuring NeuCodec tokens in tokenizer and model")
    print(f"{'=' * 70}")

    # NeuCodec FSQ: 16-bit codes → 65,536 audio tokens
    NEUCODEC_CODEBOOK_SIZE = 65536
    NUM_SPECIAL_TOKENS = 10  # same special tokens (start/end markers, etc.)

    total_audio_tokens = NEUCODEC_CODEBOOK_SIZE
    number_add_tokens = NUM_SPECIAL_TOKENS + total_audio_tokens

    print(f"  NeuCodec codebook: {NEUCODEC_CODEBOOK_SIZE:,} tokens")
    print(f"  Special tokens:    {NUM_SPECIAL_TOKENS}")
    print(f"  Total new tokens:  {number_add_tokens:,}")

    print("\n  🔄 REPLACING / ADDING NeuCodec CUSTOM TOKENS")
    new_tokens = [f"<custom_token_{i}>" for i in range(0, number_add_tokens + 1)]
    num_added = tokenizer.add_tokens(new_tokens)
    print(f"  ✓ Added {num_added} NeuCodec tokens to tokenizer")
    print(f"  ✓ New tokenizer length: {len(tokenizer):,}")
    print(f"{'=' * 70}\n")
else:
    print("\n⚠ Skipping NeuCodec token addition (add_custom_tokens=False)")
    print(f"  Current tokenizer length: {len(tokenizer):,}")
    print("  Use this when fine-tuning a model that already has NeuCodec tokens\n")

print(f"Loading model from {model_name}")

torch.cuda.empty_cache()

if is_distributed:
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        attn_implementation="sdpa",
        torch_dtype=torch.bfloat16,
        device_map=None,
    ).to(device)
else:
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        attn_implementation="sdpa",
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

# Resize embeddings to match tokenizer if we added NeuCodec tokens
if add_custom_tokens:
    old_vocab_size = model.config.vocab_size
    tokenizer_size = len(tokenizer)

    if old_vocab_size != tokenizer_size:
        print(f"\n{'=' * 70}")
        print("Resizing model embeddings to match tokenizer...")
        print(f"{'=' * 70}")

        print(f"  Old model vocab: {old_vocab_size:,}")
        print(f"  New tokenizer:   {tokenizer_size:,}")
        print(f"  Keeping base 128,256 tokens and adding NeuCodec tokens")

        model.resize_token_embeddings(tokenizer_size)
        new_vocab_size = model.config.vocab_size
        print(f"  ✓ Resized model embeddings: {old_vocab_size:,} → {new_vocab_size:,}")
        print(f"{'=' * 70}\n")

        torch.cuda.empty_cache()
    else:
        print(f"✓ Model embeddings already match tokenizer size: {old_vocab_size:,}")

model.gradient_checkpointing_enable()
torch.cuda.empty_cache()

if not is_distributed or local_rank == 0:
    for i in range(torch.cuda.device_count()):
        allocated = torch.cuda.memory_allocated(i) / 1024**3
        reserved = torch.cuda.memory_reserved(i) / 1024**3
        logger.info(f"Initial GPU {i} - Allocated: {allocated:.2f}GB, Reserved: {reserved:.2f}GB")

print(f"Loading dataset from {dsn}")
dataset = load_from_disk(dsn)
ds = dataset["train"] if "train" in dataset else dataset

if not is_distributed or local_rank == 0:
    wandb.init(project=project_name, name=run_name)

save_dir = f"./{base_repo_id}"
os.makedirs(save_dir, exist_ok=True)

training_args = TrainingArguments(
    overwrite_output_dir=False,
    num_train_epochs=epochs,
    per_device_train_batch_size=batch_size,
    logging_steps=10,
    bf16=True,
    gradient_checkpointing=True,
    gradient_accumulation_steps=4,
    output_dir=save_dir,
    report_to="wandb" if (not is_distributed or local_rank == 0) else None,
    save_steps=save_steps,
    save_total_limit=save_total_limit,
    remove_unused_columns=True,
    learning_rate=learning_rate,
    lr_scheduler_type=lr_scheduler_type,
    ddp_find_unused_parameters=False,
)


def data_collator(features):
    input_ids = [f["input_ids"] for f in features]

    if any("attention_mask" not in f for f in features):
        attention_mask = [[1] * len(ids) for ids in input_ids]
    else:
        attention_mask = [f["attention_mask"] for f in features]

    if any("labels" not in f for f in features):
        labels = input_ids
    else:
        labels = [f["labels"] for f in features]

    input_ids = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(i, dtype=torch.long) for i in input_ids],
        batch_first=True,
        padding_value=pad_token,
    )
    attention_mask = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(m, dtype=torch.long) for m in attention_mask],
        batch_first=True,
        padding_value=0,
    )
    labels = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(l, dtype=torch.long) for l in labels],
        batch_first=True,
        padding_value=-100,
    )

    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


print("Setting up custom data collator for NeuCodec TTS dataset...")

print("\n🔍 Initializing trainer...")
try:
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ds,
        data_collator=data_collator,
    )
    print(f"✓ Trainer initialized successfully on rank {local_rank}")
    if is_distributed:
        dist.barrier()
except Exception as e:
    print(f"✗ Trainer initialization failed on rank {local_rank}: {e}")
    raise

print(f"\n🔍 Starting training loop on rank {local_rank}...")
if local_rank == 0:
    print("This might take several minutes for the first step...")

torch.cuda.empty_cache()

resume_from_checkpoint_path = False
if resume_from_checkpoint:
    latest_valid_checkpoint = find_latest_valid_checkpoint(save_dir)
    if latest_valid_checkpoint:
        print(f"Resuming training from {latest_valid_checkpoint}")
        resume_from_checkpoint_path = latest_valid_checkpoint
    else:
        print("No valid checkpoint found, starting training from scratch.")

try:
    trainer.train(resume_from_checkpoint=resume_from_checkpoint_path)
    print("\n✓ Training completed successfully!")
except Exception as e:
    print(f"\n✗ Training failed with error: {e}")
    import traceback

    traceback.print_exc()
    raise
finally:
    if is_distributed:
        dist.destroy_process_group()

if not is_distributed or local_rank == 0:
    print(f"Saving model to {save_dir}")
    trainer.save_model(save_dir)
    tokenizer.save_pretrained(save_dir)



