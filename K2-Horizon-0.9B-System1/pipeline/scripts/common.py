"""Shared helpers: prompt formats, answer extraction, verifiers, code runner."""
import json, os, re, shutil, subprocess, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

MATH_SUFFIX = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
CODE_SUFFIX = "\n\nWrite the solution as a Python function in a single ```python code block."

THINK_TAGS = ["ifm|think", "ifm|think_fast", "ifm|think_faster"]


def disk_free_gb(path=ROOT):
    return shutil.disk_usage(path).free / 2**30


def require_disk(gb=12):
    free = disk_free_gb()
    if free < gb:
        sys.exit(f"Only {free:.1f} GB free, need {gb} GB. Free some space first.")


def read_jsonl(p):
    if not os.path.exists(p):
        return []
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def split_output(text):
    """Split a generation (after the prefilled open think tag) into (think, content, closed)."""
    for tag in THINK_TAGS:
        close = f"</{tag}>"
        if close in text:
            think, content = text.split(close, 1)
            return think.strip("\n"), content.strip(), True
    return text, "", False


def last_boxed(s):
    i = s.rfind("\\boxed")
    if i < 0:
        i = s.rfind("\\fbox")
        if i < 0:
            return None
    j = s.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(s)):
        if s[k] == "{":
            depth += 1
        elif s[k] == "}":
            depth -= 1
            if depth == 0:
                return s[j + 1:k]
    return None


def math_correct(pred_text, gold):
    from math_verify import parse, verify
    box = last_boxed(pred_text)
    if box is None:
        return False
    try:
        g = parse("$" + gold + "$") or parse(gold)
        p = parse("$" + box + "$") or parse(box)
        return bool(verify(g, p))
    except Exception:
        return box.strip().replace(" ", "") == gold.strip().replace(" ", "")


def extract_code(text):
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    return blocks[-1] if blocks else None


def run_python(code, timeout=15):
    """Run untrusted model code in a throwaway dir, isolated interpreter, no stdin."""
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.py")
        open(p, "w").write(code)
        env = {"PATH": "/usr/bin:/bin", "HOME": d, "PYTHONHASHSEED": "0"}
        try:
            r = subprocess.run([sys.executable, "-I", p], cwd=d, env=env, stdin=subprocess.DEVNULL,
                               capture_output=True, timeout=timeout)
            return r.returncode == 0
        except subprocess.TimeoutExpired:
            return False


def code_correct(pred_text, item):
    code = extract_code(pred_text)
    if not code:
        return False
    if item["source"] == "mbpp":
        tests = "\n".join(item["setup"].splitlines() + item["tests"])
        return run_python(code + "\n\n" + tests)
    # humaneval+
    return run_python(item["prompt_code"] + "\n" + code + "\n\n" + item["test"] + f"\n\ncheck({item['entry_point']})"
                      if f"def {item['entry_point']}" not in code else
                      code + "\n\n" + item["test"] + f"\n\ncheck({item['entry_point']})", timeout=30)


def rlvr_if_correct(text, gt):
    from third_party import if_functions as F
    g = json.loads(gt) if isinstance(gt, str) else gt
    fn = getattr(F, g.pop("func_name"))
    args = {k: v for k, v in g.items() if v is not None}
    try:
        return bool(fn(text, **args))
    except Exception:
        return False


def ifeval_correct(text, item):
    """Strict IFEval: every instruction must pass (google-research checker)."""
    from third_party import instructions_registry as R
    ok = True
    for iid, kw in zip(item["instruction_id_list"], item["kwargs"]):
        inst = R.INSTRUCTION_DICT[iid](iid)
        kw = {k: v for k, v in kw.items() if v is not None}
        inst.build_description(**kw)
        args = inst.get_instruction_args()
        if args and "prompt" in args:
            inst.build_description(prompt=item["prompt"])
        if not (text.strip() and inst.check_following(text)):
            ok = False
    return ok


def degenerate(text):
    if len(text.strip()) < 2:
        return True
    words = text.split()
    if len(words) > 60:
        # one 8-gram repeated a lot means a loop
        grams = [" ".join(words[i:i + 8]) for i in range(0, len(words) - 8)]
        top = max(grams.count(g) for g in set(grams[::7]))
        if top >= 4:
            return True
    return False


def score(item, content):
    k = item["kind"]
    if k == "math":
        return math_correct(content, item["answer"])
    if k == "code":
        return code_correct(content, item)
    if k == "rlvr_if":
        return rlvr_if_correct(content, item["ground_truth"])
    if k == "ifeval":
        return ifeval_correct(content, item)
    return not degenerate(content)  # chat
