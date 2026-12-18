import os

import gradio as gr
from dotenv import load_dotenv

from .pipeline import summarize, verify
from .premise_lookup import drug_choices, get_premise, partners_of

load_dotenv()
GEMINI = bool(os.getenv("GEMINI_API_KEY"))
if GEMINI:
    from .gemini import generate_answer

LABEL = {
    "entailment": "Supported (entailment)",
    "contradiction": "Contradicted (contradiction)",
    "neutral": "Not stated (neutral)",
}
INTRO = """# Drug–Drug Interaction Claim Verification
Pick two drugs that interact in the DDI-2013 corpus and write or generate an answer about them.
The answer is split into atomic claims, and each claim is checked against the corpus sentence (the premise).

- **Supported:** the premise says it. **Contradicted:** the premise says the opposite. **Not stated:** the premise is silent.
- **Overall verdict:** any contradicted claim makes the answer contradicted, else any unstated claim makes it not stated.
- **FActScore:** the share of claims the premise supports.

Only sentences that name both drugs and state an effect or advice become claims."""


def update_partners(drug1):
    partners = partners_of(drug1) if drug1 else []
    return gr.update(choices=partners, value=None, interactive=bool(partners),
                     label=f"Drug 2 ({len(partners)} interact with {drug1})" if drug1 else "Drug 2")


def require_drugs(drug1, drug2):
    if not drug1 or not drug2:
        raise gr.Error("Choose both drugs first.")
    premise = get_premise(drug1, drug2)
    if not premise:
        raise gr.Error(f"The corpus has no reference sentence for {drug1} and {drug2}.")
    return premise


def generate(drug1, drug2):
    premise = require_drugs(drug1, drug2)
    try:
        return generate_answer(drug1, drug2, premise)
    except Exception as e:
        raise gr.Error(f"Gemini failed ({e}). Try again, or paste your own answer.")


def check(drug1, drug2, answer):
    premise = require_drugs(drug1, drug2)
    if not answer.strip():
        raise gr.Error("Write or paste an answer first.")
    atoms = verify(premise, answer, drug1, drug2)
    if not atoms:
        return (f'**No claims found.** Each sentence needs both drug names and an effect or advice, '
                f'for example "{drug1} increases {drug2} levels".'), premise, []
    verdict, factscore, counts = summarize(atoms)
    rows = [[a["claim"], a["subject"], a["relation"], a["object"], LABEL[a["label"]], f"{a['confidence']:.0%}"]
            for a in atoms]
    summary = (f"## Overall: {LABEL[verdict]}\n\n**FActScore {factscore:.0%}.** "
               f"{counts['entailment']} of {len(atoms)} claims supported, "
               f"{counts['contradiction']} contradicted, {counts['neutral']} not stated.")
    return summary, premise, rows


def build():
    with gr.Blocks(title="DDI Claim Verification") as demo:
        gr.Markdown(INTRO)
        with gr.Row():
            drug1 = gr.Dropdown(choices=drug_choices(), label="Drug 1", filterable=True)
            drug2 = gr.Dropdown(choices=[], label="Drug 2", filterable=True, interactive=False)
        answer = gr.Textbox(label="Answer to verify", lines=5,
                            placeholder="Generate with Gemini, or paste a few sentences naming both drugs.")
        with gr.Row():
            if GEMINI:
                ask = gr.Button("Ask Gemini and check", variant="primary")
            check_btn = gr.Button("Check this text", variant="secondary" if GEMINI else "primary")
        summary = gr.Markdown()
        premise = gr.Textbox(label="Premise (DDI-2013 reference sentence)", interactive=False, lines=3)
        claims = gr.Dataframe(headers=["Claim", "Subject", "Relation", "Object", "Verdict", "Confidence"],
                              interactive=False, wrap=True)

        drug1.change(update_partners, drug1, drug2)
        inputs, outputs = [drug1, drug2, answer], [summary, premise, claims]
        check_btn.click(check, inputs, outputs)
        if GEMINI:
            ask.click(generate, [drug1, drug2], answer).success(check, inputs, outputs)
    return demo


if __name__ == "__main__":
    build().launch()
