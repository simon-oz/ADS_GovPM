# relevant_judge_llms_clean.py
"""Screen the Step 2 merge with three models and prepare a CSV for author lookup."""

import ctypes
import gc
import os
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory
from time import time_ns
from typing import List

# Set device visibility before importing PyTorch.
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"

import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline


OUTPUT_DIR = Path(__file__).resolve().parents[1] / "data" / "output"
INPUT_FILE = OUTPUT_DIR / "merged-2026-03-28.csv"
OUTPUT_FILE = OUTPUT_DIR / "merged-2026-03-28_RJ.csv"
TOPIC = '"agentic autonomous discovery" OR "Automated knowledge discovery with agent"'

# Keep the column names used by the agreement calculation in Step 7.
# Phi-4 needs room to finish reasoning before it gives its decision.
MODELS = (
    ("Qwen/Qwen3-30B-A3B", "Relevance_qwen3-30b-a3b-it", 128),
    ("Qwen/Qwen2.5-14B-Instruct", "Relevance_qwen2.5-14b-it", 128),
    ("microsoft/Phi-4", "Relevance_phi-4-15b", 4096),
)


# ---------------------------------------------------------
# GPU / CUDA memory management
# ---------------------------------------------------------
def full_cuda_reset() -> None:
    """
    Force PyTorch + CUDA to release as much GPU memory as possible.
    Helps avoid fragmentation when loading multiple large models sequentially.
    """
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

    # Attempt to return memory to OS (Linux only)
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.malloc_trim(0)
    except Exception:
        pass


def get_free_vram_gb() -> float:
    """Return the amount of free VRAM (in GB) on the current CUDA device."""
    if not torch.cuda.is_available():
        return 0
    free_bytes = torch.cuda.mem_get_info()[0]
    return free_bytes / (1024**3)


def choose_batch_size(model_name: str) -> int:
    """
    Choose an appropriate batch size based on available VRAM and model size.
    """
    free = get_free_vram_gb()

    if "phi-4-reasoning" in model_name.lower():
        return 1

    if "30b" in model_name.lower():
        if free > 20:
            return 4
        elif free > 16:
            return 2
        return 1

    if "14b" in model_name.lower():
        if free > 16:
            return 8
        elif free > 12:
            return 4
        return 2

    return 8  # Default for 7B and smaller models


# ---------------------------------------------------------
# Model loading
# ---------------------------------------------------------
def load_model(model_path: str):
    """
    Load a causal‑LM model and tokenizer into a text‑generation pipeline.

    Parameters
    ----------
    model_path : str
        Path to the model directory.

    Returns
    -------
    transformers.Pipeline
        A text‑generation pipeline ready for inference.
    """
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
        padding_side="left"
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map="auto",
        trust_remote_code=True,
        dtype="auto",
    )

    return pipeline(
        task="text-generation",
        model=model,
        tokenizer=tokenizer,
    )


# ---------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------
def build_prompts(
    df: pd.DataFrame,
    topic: str,
    abstract_limit: int = 350
) -> List[str]:
    """
    Construct relevance‑judging prompts for each paper.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain Title, Abstract, and Author Keywords.
    topic : str
        Topic string used for relevance classification.
    abstract_limit : int
        Maximum number of characters from the abstract to include.

    Returns
    -------
    List[str]
        A list of formatted prompts.
    """
    prompts: List[str] = []

    for _, row in df.iterrows():
        title = row.get("Title", "")
        abstract = row.get("Abstract", "")[:abstract_limit]
        keywords = row.get("Author Keywords", "")

        prompt = f"""
            You are a relevance‑judging assistant. 
            Your task is to classify whether a paper is relevant to the topic.

            Topic:
            {topic}

            Paper Title:
            {title}

            Abstract:
            {abstract}

            Keywords:
            {keywords}

            Instructions:
            - Respond ONLY in the following format:
            Relevance: Relevant | Not Relevant
            Reason: <one short sentence>
            - Do NOT repeat the title, abstract, or topic.
            - Do NOT restate the question.
            - Total answer must be under 50 words.

            Now provide your answer.
            """

        prompts.append(prompt)

    return prompts


# ---------------------------------------------------------
# Batched inference
# ---------------------------------------------------------
def run_batch_inference(
    pipe,
    prompts: List[str],
    max_new_tokens: int = 128,
    batch_size: int = 4
) -> List[str]:
    """
    Run batched inference using a text‑generation pipeline.

    Parameters
    ----------
    pipe : transformers.Pipeline
        Loaded text‑generation pipeline.
    prompts : List[str]
        Prompts to evaluate.
    max_new_tokens : int
        Maximum number of tokens to generate.
    batch_size : int
        Number of prompts per batch.

    Returns
    -------
    List[str]
        Generated model outputs.
    """
    outputs: List[str] = []

    for i in tqdm(range(0, len(prompts), batch_size), desc="Batch inference"):
        batch_raw_prompts = prompts[i : i + batch_size]

        # Apply chat template if available
        final_inputs = []
        for p in batch_raw_prompts:
            messages = [{"role": "user", "content": p}]
            if getattr(pipe.tokenizer, "chat_template", None):
                formatted = pipe.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,  # Qwen3 can return its decision directly.
                )
            else:
                formatted = p
            final_inputs.append(formatted)

        batch_outputs = pipe(
            final_inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            return_full_text=False,
        )
        if isinstance(batch_outputs, dict):
            batch_outputs = [batch_outputs]
        if len(batch_outputs) != len(final_inputs):
            raise ValueError(f"Expected one response per paper in batch starting at record {i + 1}.")

        for out in batch_outputs:
            if isinstance(out, list):
                out = out[0]
            text = (out.get("generated_text") or out.get("text") or "").strip()
            if not text:
                raise ValueError(f"Empty model response for record {len(outputs) + 1}.")
            # Keep the final response and reason, without a completed thinking block.
            answer = text.rpartition("</think>")[2].strip()
            outputs.append(answer or text)

    return outputs


def save_predictions(records: pd.DataFrame) -> None:
    """Publish the complete CSV in one operation and preserve any previous run."""
    with TemporaryDirectory(dir=OUTPUT_DIR) as temp:
        pending = Path(temp) / OUTPUT_FILE.name
        records.to_csv(pending, index=False, encoding="utf-8")
        if OUTPUT_FILE.exists() and OUTPUT_FILE.read_bytes() != pending.read_bytes():
            backup = OUTPUT_FILE.with_name(f"{OUTPUT_FILE.name}.{time_ns()}.bak")
            copy2(OUTPUT_FILE, backup)
            print(f"Previous output saved to {backup}")
        pending.replace(OUTPUT_FILE)
    print(f"Saved {len(records)} records to {OUTPUT_FILE}")


def main() -> None:
    if not INPUT_FILE.is_file():
        raise FileNotFoundError(f"Run Step 2 (python src/merge_files.py) to create {INPUT_FILE}")
    records = pd.read_csv(INPUT_FILE, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    required = {"Title", "Abstract", "Author Keywords", "Author full names"}
    missing = required.difference(records.columns)
    if missing:
        raise ValueError(f"Missing columns in {INPUT_FILE}: {sorted(missing)}")
    if records.empty:
        raise ValueError(f"No records in {INPUT_FILE}")

    prompts = build_prompts(records, TOPIC)
    records["Human_judge"] = ""
    for model_path, column, max_tokens in MODELS:
        print(f"\n=== Loading model: {model_path} ===")
        pipe = load_model(model_path)
        try:
            records[column] = run_batch_inference(
                pipe, prompts, max_new_tokens=max_tokens, batch_size=choose_batch_size(model_path)
            )
        finally:
            del pipe
            full_cuda_reset()

        decision = r"(?im)^[ \t]*Relevance:[ \t]*(?:Not )?Relevant[.!]?[ \t]*$"
        valid = records[column].str.count(decision).eq(1) & ~records[column].str.contains(
            "<think>", regex=False
        )
        if not valid.all():
            numbers = (records.index[~valid] + 1).tolist()
            print(f"Warning: check {column} for incomplete or unrecognised responses in records {numbers}")

    save_predictions(records)


if __name__ == "__main__":
    main()
