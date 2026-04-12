"""
File: relevance_judging.py

Purpose
-------
This script performs large‑scale relevance classification on research papers
using one or more large language models (LLMs). It loads a model pipeline,
builds prompts for each paper, runs batched inference with chat templates,
and appends the model’s relevance judgment to the dataset.

The script supports:
- GPU memory cleanup between model loads
- Automatic batch‑size selection based on available VRAM
- Prompt construction for each paper (title, abstract, keywords)
- Batched inference with chat templates
- Processing multiple input files
- Saving results to data/output/ (consistent with merge_files.py)

Folder structure
----------------
project_root/
│
├── data/
│   ├── input/      # Raw input files
│   └── output/     # Processed + relevance‑annotated files
└── src/
    └── relevance_judging.py
"""

import os
import gc
import ctypes
from typing import List

import pandas as pd
from tqdm import tqdm
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    pipeline,
)

# Ensure CUDA devices are ordered consistently
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"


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
        torch_dtype="auto",
    )

    return pipeline(
        task="text-generation",
        model=model,
        tokenizer=tokenizer,
        device_map="auto"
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
            if hasattr(pipe.tokenizer, "apply_chat_template"):
                formatted = pipe.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True
                )
            else:
                formatted = p
            final_inputs.append(formatted)

        # Run inference
        try:
            batch_outputs = pipe(
                final_inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                return_full_text=False
            )
        except Exception:
            batch_outputs = pipe(
                final_inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False
            )

        if isinstance(batch_outputs, dict):
            batch_outputs = [batch_outputs]

        for original_prompt, out in zip(final_inputs, batch_outputs):
            if isinstance(out, list):
                out = out[0]
            generated_text = out.get("generated_text") or out.get("text")
            outputs.append(generated_text.strip())

    return outputs


# ---------------------------------------------------------
# Relevance judging for a single file
# ---------------------------------------------------------
def judge_relevance(
    input_filename: str,
    pipe,
    model_path: str,
    topic: str,
) -> pd.DataFrame:
    """
    Judge relevance of papers in a given file using a single model.

    Parameters
    ----------
    input_filename : str
        Filename inside data/output/ (because this file is produced earlier).
    pipe : transformers.Pipeline
        Loaded model pipeline.
    model_path : str
        Path to the model directory.
    topic : str
        Topic string for relevance judgment.

    Returns
    -------
    pd.DataFrame
        DataFrame with a new relevance column.
    """
    input_file_abs = os.path.join(root_path, "output", input_filename)
    ext = os.path.splitext(input_filename)[1].lower()

    if ext == ".csv":
        df = pd.read_csv(input_file_abs)
    elif ext in [".xls", ".xlsx"]:
        df = pd.read_excel(input_file_abs)
    else:
        raise ValueError(f"Unsupported file type: {ext}")

    df = df.fillna("")

    # Normalize title column
    possible_title_cols = ["Title", "Article Title"]
    found_cols = [c for c in possible_title_cols if c in df.columns]

    if len(found_cols) == 0:
        raise ValueError("No Title or Article Title column found.")
    if len(found_cols) > 1:
        raise ValueError("Ambiguous: multiple title columns found.")

    df = df.rename(columns={found_cols[0]: "Title"})

    prompts = build_prompts(df, topic)
    batch_size = choose_batch_size(model_path)
    answers = run_batch_inference(pipe, prompts, batch_size=batch_size)

    model_name = os.path.basename(model_path)
    df[f"Relevance_{model_name}"] = answers

    return df


# ---------------------------------------------------------
# Process a single file
# ---------------------------------------------------------
def process_file(
    root_path: str,
    input_file: str,
    pipe,
    model_path: str,
    topic: str,
) -> None:
    """
    Process a single input file and save results to data/output/.

    Parameters
    ----------
    root_path : str
        Base directory containing data/input/ and data/output/.
    input_file : str
        Filename inside data/output/ (because this is a processed file).
    pipe : transformers.Pipeline
        Loaded model pipeline.
    model_path : str
        Path to the model directory.
    topic : str
        Topic string for relevance judgment.
    """
    output_file_abs = input_file.replace(".", "_RJ.")

    df = judge_relevance(input_file, pipe, model_path, topic)

    ext = os.path.splitext(input_file)[1].lower()

    if ext == ".csv":
        df.to_csv(output_file_abs, index=False)
    elif ext in [".xls", ".xlsx"]:
        if ext == ".xls":
            df.to_excel(output_file_abs.replace(".xls", ".xlsx"), index=False)
        else:
            df.to_excel(output_file_abs, index=False)
    else:
        raise ValueError("Output must be CSV or Excel.")

    print(f"Saved: {output_file_abs}")


# ---------------------------------------------------------
# Main execution
# ---------------------------------------------------------
root_path = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data"
)

if __name__ == "__main__":

    models: List[str] = [
        "/media/simon/Crutial-2TB/MODELS/qwen/qwen3-30b-a3b-it",
        "/media/simon/Crutial-2TB/MODELS/ms/phi-4-15b",
        "/media/simon/Crutial-2TB/MODELS/qwen/qwen2.5-14b-it",
    ]

    topic = '"agentic autonomous discovery" OR "Automated knowledge discovery with agent"'

    # IMPORTANT:
    # This file is produced earlier and stored in data/output/
    input_output_files = [
        "merged-2026-03-28_processed_filled.csv"
    ]

    for model_path in models:
        print(f"\n=== Loading model: {model_path} ===")
        pipe = load_model(model_path)

        for file_path in input_output_files:
            print(f"\n--- Processing file: {file_path} with model: {model_path} ---")
            process_file(root_path, file_path, pipe, model_path, topic)

        print(f"\n=== Unloading model: {model_path} ===")
        del pipe
        gc.collect()
        full_cuda_reset()
        torch.cuda.synchronize()
