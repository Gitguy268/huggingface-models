"""Prompt format shared by both models and by training."""
CANT = "Can't verify from Wikipedia."


def build(prompt, ctx=None):
    return (f"<ctx> {ctx} </ctx> " if ctx else "") + prompt


def fact(topic, ctx=None): return build(f"<fact> {topic} </fact>", ctx)
def question(q, ctx=None): return build(f"<q> {q} </q>", ctx)
def fix(claim, ctx=None): return build(f"<fix> {claim} </fix>", ctx)
