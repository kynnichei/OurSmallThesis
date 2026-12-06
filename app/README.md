# DDI Claim-Verification Demo

Interactive demo of the drug–drug interaction verification framework. Pick two
drugs from the DDI-2013 corpus, generate a medical answer with Gemini (or paste your
own), and the app:

1. looks up the gold DDI-2013 sentence for the pair (the **premise**) and gives it to
   **Gemini** as a reference passage (simple RAG); Gemini writes a 4-sentence answer,
2. decomposes the answer into **atomic claims** (subject – relation – object, scispaCy dependency parser),
3. classifies each claim against the same premise with the fine-tuned
   `atomic_pubmedbert` NLI model (entailment / contradiction / neutral),
4. rolls the per-claim verdicts into an **overall verdict + FActScore** (fraction of
   claims the reference supports).

Full flow: user picks drugs → premise lookup → Gemini answers from it → atomise → NLI verify → score.
You can also skip Gemini and paste any answer text to verify directly.

## Files

| File | Role |
|---|---|
| `app.py` | Gradio UI (the four thesis views) |
| `gemini.py` | Gemini call — generates the medical answer to verify |
| `pipeline.py` | `verify()` — atomise → NLI predict → aggregate |
| `atomiser.py` | atomic-claim decomposition, lifted verbatim from `2_Atomisation_patched.ipynb` |
| `premise_lookup.py` | drug pair → gold DDI-2013 premise; corpus drug list for the dropdowns |
| `requirements.txt` | deployment dependencies |

The NLI model is loaded from `../atomic_pubmedbert/`. The drug list and premises are
built from `../{train,val,test}_raw_manifest.csv`. Gemini needs `GEMINI_API_KEY` in
`../.env` (local) or a Space secret (deployed); without it the Gemini button is hidden
and you can still paste an answer.

## Run locally

A dedicated virtual environment (`.venv-app/`) is used so the notebook environment is
left untouched (scispaCy pins older numpy/scipy).

```powershell
# from the repo root
git lfs pull                                   # downloads the 418 MB model file
py -3.12 -m venv .venv-app
.\.venv-app\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv-app\Scripts\python.exe -m pip install -r app\requirements.txt

# create .env in the repo root with:  GEMINI_API_KEY=your-key

# launch locally (serves http://127.0.0.1:7860)
.\.venv-app\Scripts\python.exe -m app.app

# or launch with a temporary public link (https://xxxx.gradio.live, up to 1 week;
# the laptop and this terminal must stay on)
.\.venv-app\Scripts\python.exe -c "from app.app import build; build().launch(share=True)"
```

### Fixed public link with ngrok

The free ngrok plan gives one fixed dev domain (`https://<name>.ngrok-free.dev`), so the
link stays the same across restarts. The laptop must stay on while the app is used.

```powershell
# one-time setup
winget install --id Ngrok.Ngrok -e
ngrok config add-authtoken <your-token>     # from the ngrok dashboard; never commit it

# every time (prints the public URL on the "Forwarding" line)
powershell -ExecutionPolicy Bypass -File app\run_public.ps1
```

Visitors see an ngrok warning page on their first visit and click "Visit Site".

Run it as a module from the repo root (`-m app.app`), not `python app/app.py`, so the
package-relative imports resolve.

## Notes

- Only interacting pairs are offered: pairs with `interaction_type == "none"` are dropped,
  because their sentence does not state an interaction. Drug 1 lists drugs with at least
  3 interacting pairs (742 drugs; rare spelling variants such as "R(+) warfarin" drop out).
  Drug 2 lists every interacting partner of Drug 1.
- Each pair uses the **first** matching sentence in train → val → test order, so most
  premises come from the training data. Fine for a demo; not an evaluation.
- Gemini's format rules copy notebook 1's style (both drugs named in every sentence, clear
  effect/advice verbs, no "because"/"due to" clauses) so the rule-based atomiser can split it.
