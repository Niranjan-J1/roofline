# roofline demo (about 3 minutes)

**One line:** "Pick a model and see what it is, what to check, and whether it's likely to
fit your GPU, without downloading the weights."

## Setup (once, Windows PowerShell)

Needs Python 3.10 or newer and Git. Skip the first two lines if you have the repo.

```powershell
git clone https://github.com/Niranjan-J1/roofline.git
cd roofline
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e .
```

## Before you present (with internet)

Run these once so the model configs are saved on your computer:

```powershell
roofline Qwen/Qwen2.5-7B
roofline deepseek-ai/DeepSeek-V3
```

Then switch to offline mode, so a bad connection can't break the demo. This lasts until
you close the window:

```powershell
$env:HF_HUB_OFFLINE = "1"
```

Make the window tall (the longest output is a little over 30 lines) and the text large.
Run `cls` between steps.

## The demo

### 1. What is this model?

```powershell
roofline Qwen/Qwen2.5-7B
```

**Say:** "This read one small file, the model's config. No weights. I get its size, its
design, how big the weights are, and things to check for this model."

**Point at:** `Params`, `Weights`, then `Worth checking`. The config lists no pad ID, so
check the tokenizer before batching or training.

### 2. Will it fit my GPU?

```powershell
roofline Qwen/Qwen2.5-7B --gpus 1 --vram 24
```

**Say:** "I don't need the GPU here; I can describe it. On a 24 GB card, running the
model is likely to fit. LoRA finetuning and full training don't, and it shows the
largest part of each."

**Point at:** `Fit`, then LoRA's `largest part: activations`.

### 3. What if I change the setup?

```powershell
roofline Qwen/Qwen2.5-7B --gpus 1 --vram 24 --seq 1024
```

**Say:** "With shorter training examples, LoRA goes from 32.5 to 19.6 GB. It's now rated
tight, not a confident yes: there's little room for overhead."

### 4. What if it doesn't know?

```powershell
roofline deepseek-ai/DeepSeek-V3
```

**Say:** "This model uses a design roofline can't count. Instead of showing a wrong
number, it withholds the figures and says why. It also flags custom code to review."

**Close:** "It's a quick first check before spending GPU time. It's MIT licensed, and I'd
like to know which checks would help you."

## Say these out loud

- **Memory figures are estimates** that haven't been compared with real GPU runs. The
  training activation estimate is the least certain.
- The verdict covers **one GPU**. It doesn't advise on splitting a model across several.
- GPU detection hasn't been tested on real NVIDIA or Slurm systems. That's why this demo
  describes the GPU by hand.
- Tokenizer files aren't read yet.
- It's built for decoder-only language models. Don't invite the audience to try just any
  model: unchecked types can give wrong estimates, and are marked `NOT CHECKED`.

## Likely questions

| Question | Answer |
|---|---|
| Does it download the model? | No, only `config.json`. |
| How accurate are parameter counts? | Within 0.1% on 14 reference models; the README lists them. Other models aren't guaranteed. |
| And the memory numbers? | Not yet checked against real runs. |
| What does "24 GB" mean here? | 24 billion bytes. A card sold as 24 GB usually has about 25.8, so this is cautious. |
| Aren't there other memory calculators? | Yes. This one puts model facts, warnings and a rough fit check together. Whether that's useful enough is what I want to learn. |

## If something goes wrong

| Problem | Fix |
|---|---|
| `roofline` is not recognized | Run `.venv\Scripts\Activate.ps1` in the project folder. |
| PowerShell blocks activation | Run `.venv\Scripts\roofline.exe` in place of `roofline`. |
| "not a local path or in the HF cache" | In PowerShell run `Remove-Item Env:HF_HUB_OFFLINE`, connect, and repeat the preparation step. |
| `[ok]` and `[x]` instead of symbols | Expected where the symbols can't be printed; the meaning is the same. |
