# Psikolog Asistanı (Psychologist's Assistant)

A research prototype that turns a Turkish therapy session recording into a transcript, separates the two speakers by voice and shows which emotions the client expressed, minute by minute. It also has a client simulator for practising interview skills and a small benchmark for choosing the language model.

**It is not a medical device.** The output is a draft for a professional to check, not a diagnosis. A missing risk flag does not mean there is no risk. I have only used it with synthetic sessions, and no session recordings are in this repository.

![A synthetic session: emotion curve, transcript and turning points](docs/session.png)

*All clients shown here are fictional. The interface is in Turkish.*

## What it does

- **Transcript:** speech to text runs on the user's own computer with Whisper
- **Speakers:** splits psychologist and client by voice embeddings, not by guessing from the text
- **Emotions:** labels each client line with one of ten categories and an intensity, and quotes the words it relied on. Quotes that do not appear in the transcript are dropped
- **Voice:** marks pauses, loudness and speaking rate relative to the client's own average
- **Progress:** compares sessions of the same client by emotion, people and topics
- **Questions:** answers questions about the sessions, with quotes checked against the transcript
- **Simulator:** the model plays a client with a hidden concern, the user practises as the psychologist and then gets feedback
- **Reports:** Word and printable output

![Change in emotions over three synthetic sessions](docs/progress.png)

## Comparing models

I compared free models on 96 short Turkish client lines from 12 fictional characters. Each model picked one of ten emotions per line.

| Model | Correct | 95% interval | Macro F1 |
| --- | --- | --- | --- |
| qwen4-35b-a3b | 95/96 | 94–100% | 0.99 |
| nemotron-3.5-super-vl-120b (reasoning on) | 94/96 | 93–99% | 0.98 |
| nemotron-3.5-super-vl-120b | 87/96 | 83–95% | 0.90 |
| nemotron-3.5-lightning-30b | 57/96 | 49–69% | 0.57 |
| nemotron-3-nano-omni-30b (reasoning) | 48/96 | 40–60% | 0.48 |

**These results are preliminary.** An AI wrote both the lines and the answer key, so high scores may partly mean that the models agree with each other. The lines are clearer than real speech, each model ran once, and the results do not generalise to real therapy sessions. The next step is independent labelling by at least two people. The app already supports this and reports Cohen's kappa. It uses Wilson intervals and an exact McNemar test to compare models.

## Tech stack

| Part | Used |
| --- | --- |
| Server | Python, FastAPI |
| Speech to text | faster-whisper (Whisper large-v3, or small without a GPU) |
| Speaker separation | Resemblyzer voice encoder weights, run with NumPy |
| Language model | NVIDIA API, or a local model through Ollama |
| Synthetic voices | edge-tts |
| Front end | HTML, CSS and JavaScript in one file, no framework |

## Run it

On Windows with Python installed:

1. Copy `ayarlar.env.example` to `ayarlar.env` and add an NVIDIA API key, or leave it empty and install [Ollama](https://ollama.com) with `ollama pull qwen3:8b`.
2. Double-click `baslat.bat`. The first run downloads about 1.5 GB, and Whisper downloads about 3 GB more at the first session.
3. Create a synthetic session from **Yeni seans** (New session).

On other systems: `pip install -r requirements.txt`, then `python baslat.py`. I have only used it on Windows.

## Privacy

The app listens only on `127.0.0.1`. Audio and transcripts stay in the local `veri/` folder, which git ignores. With the NVIDIA API, the **transcript text is sent to NVIDIA**. With Ollama, it stays on the computer. Do not use it with real client recordings without consent and the required legal and ethical approval.

## Code guide

The code and comments are in Turkish. The main files are in `uygulama/`:

| File | Purpose |
| --- | --- |
| `sunucu.py` | API and processing queue |
| `transkript.py`, `konusan.py`, `ses.py` | speech to text, speakers, voice measures |
| `analiz.py` | emotion labels, summaries, questions |
| `simulator.py` | client simulator |
| `yaris.py`, `yaris_sozler.py` | benchmark and its 96 lines |
| `ornek.py`, `ornek_kisiler.py` | synthetic sessions |

## How it was built

I designed this project and built it with AI assistance (Claude). I chose the goals and features, tested the app and decided what to change. The AI wrote much of the code and the synthetic dialogues.

Third-party parts: Resemblyzer weights (Apache-2.0) and the hunspell-tr dictionary by Harun Reşit Zafer (MIT). Their licences are in `uygulama/`. The Onest and Literata fonts embedded in the page use the SIL Open Font License.

## Planned

English, Spanish and German versions. The app currently works only in Turkish: the interface, the model instructions, the spelling check and the synthetic sessions all need to be adapted, and the benchmark repeated for each language.

## Status

This project is still being developed.
