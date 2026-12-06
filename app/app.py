"""Gradio demo for the DDI claim-verification framework.

The user picks two drugs, gets an answer from Gemini (or pastes one), and sees the
four thesis views: the reference sentence (premise), the decomposition into atomic
claims, each claim's entailment/contradiction/neutral label, and the overall verdict
with FActScore.

Run locally:  python -m app.app      (from the repo root)
"""
from __future__ import annotations

import gradio as gr

from .pipeline import verify
from .premise_lookup import drug_choices, get_premise, partners_of

try:
    from .gemini import generate_answer
    _GEMINI_READY = True
except Exception:
    # google-genai / key not available: the Gemini button is hidden, pasting still works.
    _GEMINI_READY = False

_LABEL = {
    "entailment": "Supported (entailment)",
    "contradiction": "Contradicted (contradiction)",
    "neutral": "Not stated (neutral)",
}
_EMPTY_RESULT = "Results appear here after you check an answer."
_HOW_IT_WORKS = """
The answer is split into short claims. Each claim is compared with the reference
sentence from the DDI-2013 corpus:

- **Supported (entailment):** the reference says it.
- **Contradicted (contradiction):** the reference says the opposite.
- **Not stated (neutral):** the reference does not say it either way.

**Overall verdict:** one contradicted claim makes the whole answer contradicted.
Otherwise, one claim that is not stated makes it not stated. The answer is supported
only when every claim is supported.

**FActScore** is the share of claims that the reference supports.

A sentence becomes a claim only when it names both drugs and states an effect or
advice (for example "Rifampin decreases warfarin levels"). Other sentences are skipped.
"""


def _update_partners(drug1):
    """Limit Drug 2 to drugs that interact with Drug 1 in the corpus (Input Terbatas)."""
    if not drug1:
        return gr.update(choices=[], value=None, label="Drug 2 (choose Drug 1 first)", interactive=False)
    partners = partners_of(drug1)
    return gr.update(choices=partners, value=None, interactive=True,
                     label=f"Drug 2 ({len(partners)} drugs interact with {drug1})")


def _generate(drug1, drug2):
    if not drug1 or not drug2:
        raise gr.Error("Choose both drugs first.")
    premise = get_premise(drug1, drug2)
    if not premise:
        raise gr.Error(f"The corpus has no reference sentence for {drug1} and {drug2}.")
    try:
        return generate_answer(drug1, drug2, premise)
    except Exception as e:
        raise gr.Error(f"Gemini did not answer ({e}). Try again, or paste your own answer.")


def _run(drug1, drug2, answer):
    if not drug1 or not drug2:
        raise gr.Error("Choose both drugs first.")
    if not answer or not answer.strip():
        raise gr.Error("Write or paste an answer first.")

    res = verify(answer, drug1, drug2)
    if not res.premise:
        return f"**No reference sentence.** {res.note}", "", []
    if not res.atoms:
        return (f"**No claims to check.** {res.note} Each sentence needs both drug names and an "
                f"effect or advice, for example \"{drug1} increases {drug2} levels\"."), res.premise, []

    rows = [[a.hypothesis, a.subject, a.relation, a.object, _LABEL[a.label], f"{a.probs[a.label]:.0%}"]
            for a in res.atoms]
    n, c = len(res.atoms), res.label_counts
    verdict = (
        f"## Overall: {_LABEL[res.verdict]}\n\n"
        f"**FActScore {res.factscore:.0%}.** {c.get('entailment', 0)} of {n} claims are supported by the "
        f"reference, {c.get('contradiction', 0)} contradicted, {c.get('neutral', 0)} not stated."
    )
    return verdict, res.premise, rows


def build():
    with gr.Blocks(title="DDI Claim Verification") as demo:
        gr.Markdown(
            "# Drug interaction claim checker\n"
            "Choose two drugs, get an answer about how they interact, and see which of its claims "
            "the DDI-2013 reference sentence supports."
        )

        gr.Markdown("### 1. Choose two drugs")
        with gr.Row():
            drug1 = gr.Dropdown(choices=drug_choices(), label="Drug 1", filterable=True)
            drug2 = gr.Dropdown(choices=[], label="Drug 2 (choose Drug 1 first)",
                                filterable=True, interactive=False)
        drug1.change(_update_partners, inputs=drug1, outputs=drug2)

        gr.Markdown("### 2. Get an answer")
        answer = gr.Textbox(
            label="Answer to check",
            placeholder=("Click \"Ask Gemini and check\", or paste a few sentences about how the two drugs interact."
                         if _GEMINI_READY else "Paste a few sentences about how the two drugs interact."),
            lines=4,
        )
        with gr.Row():
            if _GEMINI_READY:
                ask_btn = gr.Button("Ask Gemini and check", variant="primary")
            check_btn = gr.Button("Check this text", variant="secondary" if _GEMINI_READY else "primary")

        gr.Markdown("### 3. Result")
        verdict = gr.Markdown(_EMPTY_RESULT)
        premise_box = gr.Textbox(label="Reference sentence from DDI-2013 (premise)", interactive=False, lines=2)
        claims = gr.Dataframe(
            headers=["Atomic claim", "Subject", "Relation", "Object", "Result", "Confidence"],
            value=[], interactive=False, wrap=True,
        )
        with gr.Accordion("How the result is decided", open=False):
            gr.Markdown(_HOW_IT_WORKS)

        outputs = [verdict, premise_box, claims]
        check_btn.click(_run, inputs=[drug1, drug2, answer], outputs=outputs)
        if _GEMINI_READY:
            ask_btn.click(_generate, inputs=[drug1, drug2], outputs=answer).success(
                _run, inputs=[drug1, drug2, answer], outputs=outputs)

    return demo


if __name__ == "__main__":
    build().launch()
