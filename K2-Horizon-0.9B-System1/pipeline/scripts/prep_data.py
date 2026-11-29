"""Build prompt pools: data/pool_train.jsonl (teacher prompts) and data/eval.jsonl (held-out)."""
import json, random, sys
from datasets import load_dataset
sys.path.insert(0, __import__("os").path.dirname(__file__))
from common import MATH_SUFFIX, CODE_SUFFIX, last_boxed

rng = random.Random(1234)
train, ev = [], []

# --- math: GSM8K (MIT) + MATH (MIT) ---------------------------------------
g = load_dataset("openai/gsm8k", "main")
for i, r in enumerate(g["train"]):
    train.append(dict(id=f"gsm8k-{i}", source="gsm8k", kind="math", prompt=r["question"] + MATH_SUFFIX,
                      answer=r["answer"].split("####")[-1].strip().replace(",", "")))
gt = list(enumerate(g["test"])); rng.shuffle(gt)
for i, r in gt[:200]:
    ev.append(dict(id=f"gsm8k-test-{i}", source="gsm8k", kind="math", prompt=r["question"] + MATH_SUFFIX,
                   answer=r["answer"].split("####")[-1].strip().replace(",", "")))

m500 = load_dataset("HuggingFaceH4/MATH-500")["test"]
m500_problems = set(r["problem"] for r in m500)
for cfg in ["algebra", "counting_and_probability", "geometry", "intermediate_algebra",
            "number_theory", "prealgebra", "precalculus"]:
    d = load_dataset("EleutherAI/hendrycks_math", cfg)["train"]
    for i, r in enumerate(d):
        a = last_boxed(r["solution"])
        if a is None or r["problem"] in m500_problems:
            continue
        train.append(dict(id=f"math-{cfg}-{i}", source="math", kind="math", level=r["level"],
                          prompt=r["problem"] + MATH_SUFFIX, answer=a))
mt = list(enumerate(m500)); rng.shuffle(mt)
for i, r in mt[:100]:
    ev.append(dict(id=f"math500-{r['unique_id']}", source="math500", kind="math",
                   prompt=r["problem"] + MATH_SUFFIX, answer=r["answer"]))

# --- code: MBPP non-test splits (CC-BY-4.0); eval HumanEval+ (Apache-2.0) --
mb = load_dataset("google-research-datasets/mbpp", "full")
for split in ["train", "validation", "prompt"]:
    for r in mb[split]:
        train.append(dict(id=f"mbpp-{r['task_id']}", source="mbpp", kind="code",
                          prompt=r["text"] + "\nYour code should pass this test:\n" + r["test_list"][0] + CODE_SUFFIX,
                          setup=r["test_setup_code"], tests=r["test_list"]))
for r in load_dataset("evalplus/humanevalplus")["test"]:
    ev.append(dict(id=r["task_id"].replace("/", "-"), source="humaneval+", kind="code",
                   prompt="Complete this Python function:\n\n```python\n" + r["prompt"] + "```" + CODE_SUFFIX,
                   prompt_code=r["prompt"], test=r["test"], entry_point=r["entry_point"]))

# --- instruction following: RLVR-IFeval (ODC-BY); eval google/IFEval -------
rl = list(load_dataset("allenai/RLVR-IFeval")["train"]); rng.shuffle(rl)
for i, r in enumerate(rl[:3000]):
    train.append(dict(id=f"rlvrif-{i}", source="rlvr-ifeval", kind="rlvr_if",
                      prompt=r["messages"][0]["content"], ground_truth=r["ground_truth"]))
ife = list(load_dataset("google/IFEval")["train"]); rng.shuffle(ife)
for r in ife[:200]:
    ev.append(dict(id=f"ifeval-{r['key']}", source="ifeval", kind="ifeval", prompt=r["prompt"],
                   instruction_id_list=r["instruction_id_list"], kwargs=r["kwargs"]))

# --- chat: OpenAssistant oasst2 English first turns (Apache-2.0) -----------
oa = load_dataset("OpenAssistant/oasst2")["train"]
roots = [r for r in oa if r["parent_id"] is None and r["lang"] == "en" and r["role"] == "prompter"
         and 20 < len(r["text"]) < 1500 and not r["deleted"]]
rng.shuffle(roots)
for r in roots[:2500]:
    train.append(dict(id=f"oasst2-{r['message_id']}", source="oasst2", kind="chat", prompt=r["text"]))
chat_eval = [
    "Hi! How are you today?", "What's the capital of Australia?", "Give me three tips for sleeping better.",
    "Translate 'good morning, how did you sleep?' into Dutch.", "Write a haiku about a black labrador chasing a laser dot.",
    "What is the difference between RAM and storage?", "Summarize the plot of Romeo and Juliet in two sentences.",
    "Is a tomato a fruit or a vegetable?", "Suggest a name for a cozy coffee shop.", "How many legs does a spider have?",
    "Explain what an API is to a ten-year-old.", "What should I pack for a weekend hiking trip?",
    "Convert 72 degrees Fahrenheit to Celsius.", "Write a one-line git commit message for fixing a typo in the README.",
    "What year did the first human land on the Moon?", "Recommend a good beginner programming language and say why.",
    "What does 'carpe diem' mean?", "Give me a quick vegetarian dinner idea.",
    "Why do cats purr?", "What's a polite way to decline a meeting invite?",
]
for i, p in enumerate(chat_eval):
    ev.append(dict(id=f"chat-{i}", source="chat", kind="chat", prompt=p))

rng.shuffle(train)
with open("data/pool_train.jsonl", "w") as f:
    for r in train:
        f.write(json.dumps(r) + "\n")
with open("data/eval.jsonl", "w") as f:
    for r in ev:
        f.write(json.dumps(r) + "\n")
from collections import Counter
print("train", Counter(r["source"] for r in train)); print("eval", Counter(r["source"] for r in ev))
