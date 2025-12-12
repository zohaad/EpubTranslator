# EPUB Translator

EPUB → OpenRouter → EPUB translator that preserves structure (anchors, images, footnotes) and resumes from cached batches.

## Features
- Translates visible text nodes only; skips scripts/styles/head.
- Keeps manifest/spine/resources intact; rewrites docs in place.
- Batch translation with rolling context; retries/splits on count mismatches.
- Cached inputs/outputs per batch in per-book folders (`input/<book>/`, `output/<book>/`); resumes without reusing tokens.
- TOC/Nav/NCX translation: uses section headings when available; otherwise calls the model with section context.

## Requirements
- Python 3.10+ (uses `openai` v1 client, `ebooklib`, `beautifulsoup4`, `lxml`).
- Env var `OPENROUTER_KEY` set to your OpenRouter API key.

Install deps (inside your virtualenv):
```bash
pip install ebooklib beautifulsoup4 lxml openai
```

## Usage
Translate Dutch → English with defaults (model `google/gemini-2.5-flash`, output `output.epub`):
```bash
export OPENROUTER_KEY=sk-...
python epub_translator.py example.epub Dutch English
```

Custom output/model, smaller batches:
```bash
python epub_translator.py input.epub Dutch English my_translated.epub \
  --model google/gemini-2.5-flash --batch-size 30 --max-retries 2
```

Dry-run (stub translations, for pipeline testing):
```bash
python epub_translator.py input.epub Dutch English --dry-run
```

## How it works
- Parses each EPUB document, extracts visible text nodes, and translates in batches.
- Rolling context (`--context-size`) keeps style/consistency.
- Batches/outputs are cached under `input/` and `output/`; reruns reuse them.
- TOC labels are set from section headings when available; otherwise translated with section context to keep wording/numbering aligned.
- Fallback guards prevent empty docs and missing TOC uids before writing the EPUB.

## Notes
- Keep `--batch-size` modest (20–40) for long paragraphs to reduce model drift.
- If you change the model or languages, rerun without deleting caches if you want to reuse previous batches; delete `input/` and `output/` to force fresh translations.***
