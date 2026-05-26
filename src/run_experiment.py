# src/run_experiment.py

import os
from datetime import datetime
from dotenv import load_dotenv

from langsmith import Client
from langsmith.evaluation import evaluate

from langchain import hub

from metrics import (
    evaluate_f1_score,
    evaluate_clarity,
    evaluate_precision,
)

from utils import get_llm

load_dotenv()

# =========================================================
# CONFIGURAÇÕES
# =========================================================

NUM_RUNS = 4
MAX_CONCURRENCY = 4

PROJECT_NAME = os.getenv(
    "LANGSMITH_PROJECT",
    "prompt-optimization-challenge-resolved"
)

USERNAME = os.getenv("USERNAME_LANGSMITH_HUB")

PROMPT_NAME = f"{USERNAME}/bug_to_user_story_v2"

DATASET_NAME = f"{PROJECT_NAME}-eval"

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")

# =========================================================
# CLIENT / PROMPT / LLM
# =========================================================

client = Client()

print("=" * 70)
print("RUNNING LANGSMITH EXPERIMENTS")
print("=" * 70)

print(f"\nPrompt: {PROMPT_NAME}")
print(f"Dataset: {DATASET_NAME}")
print(f"Provider: {LLM_PROVIDER}")
print(f"Model: {LLM_MODEL}")
print(f"Runs: {NUM_RUNS}\n")

print("Loading prompt from LangSmith Hub...")

prompt = hub.pull(PROMPT_NAME)

print("✓ Prompt loaded successfully")

llm = get_llm(temperature=0)

chain = prompt | llm

# =========================================================
# TARGET FUNCTION
# =========================================================

def target(inputs: dict) -> dict:
    """
    Função executada pelo evaluate().
    """

    response = chain.invoke(inputs)

    return {
        "answer": response.content
    }


# =========================================================
# EVALUATORS
# =========================================================

def f1_evaluator(run, example):

    question = (
        example.inputs.get("question")
        or example.inputs.get("bug_report")
        or str(example.inputs)
    )

    reference = example.outputs.get("reference", "")

    result = evaluate_f1_score(
        question=question,
        answer=run.outputs["answer"],
        reference=reference
    )

    return {
        "key": "f1_score",
        "score": result["score"],
        "comment": result.get("reasoning", "")
    }


def clarity_evaluator(run, example):

    question = (
        example.inputs.get("question")
        or example.inputs.get("bug_report")
        or str(example.inputs)
    )

    reference = example.outputs.get("reference", "")

    result = evaluate_clarity(
        question=question,
        answer=run.outputs["answer"],
        reference=reference
    )

    return {
        "key": "clarity",
        "score": result["score"],
        "comment": result.get("reasoning", "")
    }


def precision_evaluator(run, example):

    question = (
        example.inputs.get("question")
        or example.inputs.get("bug_report")
        or str(example.inputs)
    )

    reference = example.outputs.get("reference", "")

    result = evaluate_precision(
        question=question,
        answer=run.outputs["answer"],
        reference=reference
    )

    return {
        "key": "precision",
        "score": result["score"],
        "comment": result.get("reasoning", "")
    }


# =========================================================
# EXECUÇÃO DOS EXPERIMENTOS
# =========================================================

timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")

print("=" * 70)
print("STARTING EXPERIMENTS")
print("=" * 70)

for run_number in range(1, NUM_RUNS + 1):

    experiment_name = (
        f"bug-to-user-story-v2-{timestamp}-run-{run_number}"
    )

    print(f"\n[{run_number}/{NUM_RUNS}] Running experiment:")
    print(f"   {experiment_name}")

    try:

        results = evaluate(
            target,
            data=DATASET_NAME,
            evaluators=[
                f1_evaluator,
                clarity_evaluator,
                precision_evaluator,
            ],
            experiment_prefix=experiment_name,
            max_concurrency=MAX_CONCURRENCY,
            metadata={
                "prompt_name": PROMPT_NAME,
                "dataset": DATASET_NAME,
                "provider": LLM_PROVIDER,
                "model": LLM_MODEL,
                "iteration": run_number,
                "temperature": 0,
            }
        )

        print("   ✓ Experiment completed successfully")

    except Exception as e:

        print(f"   ❌ Experiment failed: {e}")

print("\n" + "=" * 70)
print("ALL EXPERIMENTS FINISHED")
print("=" * 70)

print("\nCheck results at:")
print(f"https://smith.langchain.com/")