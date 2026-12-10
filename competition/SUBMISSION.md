# Thinking-mode recovery for Inkling 2 Mini

- Track `ft-inkling` and model `thinkingmachines/Inkling-2-Mini`
- Team lead @mohi-devhub and intended public branch `sob`
- Staged draft with `final_review: false`

## Method and result

Final-only SFT suppressed native thinking on arithmetic prompts. The submitted attention adapter uses explicit thinking modes and verified stock traces alongside the screened SOB rows. The manifest reports 87.12% official SOB Overall compared with 86.51% for stock. The frozen leaderboard claim remains NO-GO. Each model has three full repeated evaluations. The writeup records the quality trade-off and held-out general checks. [Writeup Space](https://huggingface.co/spaces/achu-mohith/inkling-mini-sob-writeup) · [Writeup source](SOB_WRITEUP.md) · [Measured results](../reports/gate9c.md)

## Reproduce

Use the Halo Hopper 1.3.0 image for SFT. Run the original recipe and evaluate `checkpoint-74` from that run. The evaluator uses the pinned Inkling-compatible inference image. [Reproduction commands](SOB_REPRODUCE.md)

```bash
python scripts/competition/sob_reproduce_training.py --work-dir /tmp/halo-sob-train
python3 scripts/competition/sob_submission_eval.py --adapter achu-mohith/inkling-mini-sob-checkpoint-74
```

The data reuses screened, licensed SOB and OpenAssistant rows plus thinking traces generated on Modal with the pinned stock Mini. The official benchmark uses OCR text and transcripts. [Manifest](submission.yaml) · [Data provenance](../reports/gate9c-data.json)

## Acknowledgment

- Rules read and accepted by @mohi-devhub, 2026-12-04
