# Deploying the demo

The demo is a single Gradio app (`demo/app.py`). It needs one or more choreography packs (`docs/PACK_FORMAT.md`).
Pose runs on CPU (onnxruntime); a 100 s routine takes several minutes on a CPU-only host at 15 fps
(choose "快（7.5 fps）" to halve it), much less on a GPU.

## Local

```bash
pip install -e ".[demo]"
RULETRACE_PACKS=packs python demo/app.py          # http://127.0.0.1:7860
```

## Hugging Face Spaces (international)

```bash
python scripts/make_space.py --pack packs/aerobics_v1 --out space/
cd space
git init && git remote add origin https://huggingface.co/spaces/<user>/ruletrace
git add . && git commit -m "RuleTrace demo" && git push -u origin main
```

Hardware: "CPU basic" works; "T4 small" makes pose much faster (install `onnxruntime-gpu` instead of `onnxruntime`).

## ModelScope 创空间 (mainland China)

ModelScope Studio accepts the same Gradio folder. Create a Studio (Gradio SDK), push the `space/` folder produced
above, and keep `README.md`'s front matter (ModelScope ignores fields it does not know).

## Docker (any server)

```bash
docker build -t ruletrace-demo .
docker run --rm -p 7860:7860 -v $PWD/packs:/app/packs ruletrace-demo
```

## Optional: MLLM feedback

Feedback text and visual-only checks need a vision-language model behind an Ollama or OpenAI-compatible endpoint:

```bash
RULETRACE_LLM_BACKEND=openai RULETRACE_LLM_URL=https://<host>/v1 RULETRACE_LLM_MODEL=<vl-model> RULETRACE_LLM_KEY=... \
python demo/app.py
```

On Spaces, set these as *secrets*, never in files. Without them the checkbox is disabled and scores are unchanged
(the MLLM never produces the score).

## Settings

| variable | default | meaning |
|---|---|---|
| `RULETRACE_PACKS` | `packs/` | folder with pack sub-folders |
| `RULETRACE_KEEP_MINUTES` | 60 | reports are deleted after this |
| `RULETRACE_MAX_SECONDS` | 240 | longest accepted video |
| `RULETRACE_CONCURRENCY` | 1 | parallel analyses |
