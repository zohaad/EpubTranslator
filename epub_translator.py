#!/usr/bin/env python3
"""
EPUB → OpenRouter → EPUB translator that preserves structure (images/anchors/footnotes).

Libraries:
- ebooklib: EPUB read/write.
- beautifulsoup4: XHTML parsing for text-node extraction.
- openai>=1.35: OpenRouter-compatible client (set base_url).

Behavior:
- Translates visible text nodes (skipping script/style/head) in batches with rolling context.
- Preserves manifest/spine/resources; writes mutated EPUB.
- Resumes from cached batches; TOC/nav translated with section headings when available.
- Set OPENROUTER_KEY in the environment; model defaults to google/gemini-2.5-flash.
"""

import argparse
import os
from pathlib import Path
from typing import List, Optional, Tuple

try:
    import ebooklib
    from ebooklib import epub
except ImportError:  # pragma: no cover - optional dependency notice
    ebooklib = None
    epub = None

try:
    from bs4 import (
        BeautifulSoup,
        NavigableString,
        Comment,
        Doctype,
        ProcessingInstruction,
        Declaration,
    )
except ImportError:  # pragma: no cover
    BeautifulSoup = None
    NavigableString = None
    Comment = None
    Doctype = None
    ProcessingInstruction = None
    Declaration = None

try:
    from lxml import html as lxml_html
except ImportError:  # pragma: no cover
    lxml_html = None

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover
    OpenAI = None


def _require(module, name: str, hint: str):
    """Fail fast with a clear install hint when an optional dependency is missing."""
    if module is None:
        raise RuntimeError(f"{name} is required. Install it with: {hint}")
    return module


def _translate_segments(
    segments: List[str],
    model: str,
    api_key: str,
    source_lang: str,
    target_lang: str,
    context_size: int = 12,
    batch_size: int = 52,
    max_retries: int = 1,
    dry_run: bool = False,
    offline_only: bool = False,
    log_input_dir: Optional[str] = None,
    log_output_dir: Optional[str] = None,
) -> List[str]:
    """Translate text segments in batches while keeping a rolling context."""
    OpenAI = globals().get("OpenAI")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")

    system_prompt = (
        f"You are a careful literary translator. Translate from {source_lang} to {target_lang}. "
        "Return one output per input segment, aligned 1:1, keep minimal formatting, "
        "and do not drop or merge segments."
    )
    separator = "<|PARA_SEP|>"
    translations: List[str] = []
    context_pairs: List[Tuple[str, str]] = []
    client = None if dry_run or OpenAI is None or not api_key else OpenAI(
        base_url="https://openrouter.ai/api/v1", api_key=api_key
    )

    def _load_cached(batch: List[str], batch_idx: str) -> Optional[List[str]]:
        if not log_output_dir:
            return None
        path = os.path.join(log_output_dir, f"batch_{batch_idx}.txt")
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                raw = f.read()
            parts = [p.strip() for p in raw.split(separator) if p.strip()]
            if len(parts) == len(batch):
                return parts
        # Try split children if present
        if len(batch) > 1:
            mid = len(batch) // 2
            left = _load_cached(batch[:mid], f"{batch_idx}a")
            right = _load_cached(batch[mid:], f"{batch_idx}b")
            if left is not None and right is not None:
                return left + right
        return None

    def process_batch(batch: List[str], batch_idx: str) -> List[str]:
        """Translate a batch; if it comes back short after retries, split and retry sub-batches."""
        cached = _load_cached(batch, batch_idx)
        if cached is not None:
            return cached

        context_block = "\n".join(
            f"- Source: {src}\n  Translation: {tgt}" for src, tgt in context_pairs[-context_size:]
        )
        numbered_batch = "\n".join(f"{idx}. {para}" for idx, para in enumerate(batch, 1))
        user_prompt = [
            "Translate the Dutch segments below to English.",
            f"Return exactly one translation per segment, in order, separated by the delimiter {separator}.",
            "Do not add numbering or commentary—only the translations separated by the delimiter.",
        ]
        if context_block:
            user_prompt.append(
                f"Recent context (last {len(context_pairs[-context_size:])} segments):\n{context_block}"
            )
        user_prompt.append(f"Segments to translate:\n{numbered_batch}")
        user_content = "\n\n".join(user_prompt)

        if log_input_dir:
            os.makedirs(log_input_dir, exist_ok=True)
            with open(os.path.join(log_input_dir, f"batch_{batch_idx}.txt"), "w", encoding="utf-8") as f:
                f.write(f"System:\n{system_prompt}\n\nUser:\n{user_content}\n")

        if client is None:
            # Offline path: only allowed if we have cached translations.
            cached = _load_cached(batch, batch_idx)
            if cached is not None:
                batch_translations = cached
                raw = separator.join(cached)
            elif dry_run:
                batch_translations = [f"[stub translation] {p}" for p in batch]
                raw = "\n".join(batch_translations)
            elif offline_only:
                raise RuntimeError(
                    "No API key set and no cached translation for batch "
                    f"{batch_idx}. Provide OPENROUTER_KEY or run with --dry-run."
                )
            else:
                batch_translations = [f"[stub translation] {p}" for p in batch]
                raw = "\n".join(batch_translations)
        else:
            attempt = 0
            raw = ""
            while True:
                response = client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_content},
                    ],
                )
                raw = response.choices[0].message.content
                parts = [p.strip() for p in raw.split(separator) if p.strip()]
                if len(parts) == len(batch):
                    batch_translations = parts
                    break
                attempt += 1
                if attempt > max_retries:
                    # Log the failure before splitting or raising.
                    if log_output_dir:
                        os.makedirs(log_output_dir, exist_ok=True)
                        with open(
                            os.path.join(log_output_dir, f"batch_{batch_idx}_fail.txt"), "w", encoding="utf-8"
                        ) as f:
                            f.write(raw)
                    # If we can, split the batch to salvage progress.
                    if len(batch) > 1:
                        mid = len(batch) // 2
                        left = process_batch(batch[:mid], f"{batch_idx}a")
                        context_pairs.extend(zip(batch[:mid], left))
                        context_pairs[:] = context_pairs[-context_size:]
                        right = process_batch(batch[mid:], f"{batch_idx}b")
                        return left + right
                    raise RuntimeError(
                        f"Expected {len(batch)} translations, got {len(parts)}. Raw response:\n{raw}"
                    )
                # Strengthen the instruction and retry.
                user_prompt.append(
                    f"Retry #{attempt}: You must return exactly {len(batch)} segments, "
                    f"separated by {separator}, nothing else. If unsure, repeat the source segment unchanged."
                )
                user_content = "\n\n".join(user_prompt)

        if log_output_dir:
            os.makedirs(log_output_dir, exist_ok=True)
            with open(os.path.join(log_output_dir, f"batch_{batch_idx}.txt"), "w", encoding="utf-8") as f:
                f.write(raw)
        return batch_translations

    batch_counter = 0
    for start in range(0, len(segments), batch_size):
        batch = segments[start : start + batch_size]
        idx_str = f"{batch_counter:04d}"
        batch_counter += 1
        batch_translations = process_batch(batch, idx_str)
        translations.extend(batch_translations)
        context_pairs.extend(zip(batch, batch_translations))
        context_pairs = context_pairs[-context_size:]

    return translations


def _build_translated_epub(book, output_path: str, fallback_content: Optional[dict] = None):
    """Write out the mutated EPUB, preserving manifest/spine/resources."""
    epub = _require(globals().get("epub"), "ebooklib", "pip install ebooklib")
    _ensure_toc_uids(book)
    _ensure_nonempty_documents(book, fallback_content or {})
    epub.write_epub(output_path, book)


def _ensure_toc_uids(book) -> None:
    """ebooklib requires toc entries to have a uid; set missing ones."""
    seen = set()
    counter = 0

    def touch(item):
        nonlocal counter
        if getattr(item, "uid", None):
            seen.add(item.uid)
            return
        counter += 1
        candidate = f"toc-{counter}"
        while candidate in seen:
            counter += 1
            candidate = f"toc-{counter}"
        try:
            item.uid = candidate
        except Exception:
            pass
        seen.add(candidate)

    def walk(entry):
        if isinstance(entry, (list, tuple)):
            for e in entry:
                walk(e)
            return
        try:
            touch(entry)
        except Exception:
            return
        # Nested toc entries can be (item, children)
        if isinstance(entry, tuple) and len(entry) == 2 and isinstance(entry[1], (list, tuple)):
            walk(entry[1])

    walk(book.toc)


def _ensure_nonempty_documents(book, fallback_content: dict) -> None:
    """Ensure ITEM_DOCUMENT entries are not empty to avoid lxml parser errors."""
    ebooklib = _require(globals().get("ebooklib"), "ebooklib", "pip install ebooklib")
    BeautifulSoup = globals().get("BeautifulSoup")
    lxml_html_local = globals().get("lxml_html")
    items = list(book.get_items_of_type(ebooklib.ITEM_DOCUMENT))

    def restore_or_stub(it):
        title = getattr(it, "title", None) or it.file_name or "Untitled"
        restored = False
        if it.file_name in fallback_content:
            original = fallback_content[it.file_name]
            if original and original.strip():
                it.set_content(original)
                restored = True
        if restored:
            try:
                print(f"[warn] Restored original content for: {it.file_name}")
            except Exception:
                pass
            return
        stub = f"""<?xml version="1.0" encoding="utf-8"?>
<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml">
  <head><title>{title}</title></head>
  <body><p></p></body>
</html>"""
        it.set_content(stub.encode("utf-8"))
        try:
            print(f"[warn] Stubbed empty document: {it.file_name}")
        except Exception:
            pass

    for item in items:
        content = item.get_content() or b""
        content_str = content.decode("utf-8", errors="ignore") if isinstance(content, (bytes, bytearray)) else str(content)
        needs_stub = False
        if not content_str or not content_str.strip():
            needs_stub = True
        else:
            if BeautifulSoup:
                soup = BeautifulSoup(content_str, "html.parser")
                body = soup.find("body")
                if not body or not body.decode_contents().strip():
                    needs_stub = True
                # ebooklib's get_body_content strips outer tags; make sure inner body has text/children
                elif not body.text.strip() and not body.find():
                    needs_stub = True
            else:
                # Fallback heuristic
                if "<body" not in content_str.lower():
                    needs_stub = True
        if not needs_stub:
            # lxml-based check similar to ebooklib nav generation.
            try:
                body_bytes = item.get_body_content()
                if not body_bytes or not body_bytes.strip():
                    needs_stub = True
                elif lxml_html_local:
                    try:
                        lxml_html_local.document_fromstring(body_bytes)
                    except Exception:
                        needs_stub = True
            except Exception:
                needs_stub = True

        if needs_stub:
            restore_or_stub(item)

    # Second pass: enforce lxml parse success for body content
    if lxml_html_local:
        for item in items:
            try:
                body_bytes = item.get_body_content()
                if not body_bytes or not body_bytes.strip():
                    restore_or_stub(item)
                    continue
                lxml_html_local.document_fromstring(body_bytes)
            except Exception:
                restore_or_stub(item)


def _translate_toc_labels(
    book,
    model: str,
    api_key: str,
    source_lang: str,
    target_lang: str,
    context_size: int,
    batch_size: int,
    max_retries: int,
    dry_run: bool,
    offline_only: bool,
    log_input_dir: Optional[str],
    log_output_dir: Optional[str],
    original_docs: dict,
) -> None:
    """Translate book.toc labels so regenerated nav/NCX are in the target language."""
    if not book.toc:
        return
    if (not api_key) and not dry_run:
        print("[warn] Skipping TOC translation (no API key).")
        return

    OpenAI = globals().get("OpenAI")
    client = None if dry_run or OpenAI is None or not api_key else OpenAI(
        base_url="https://openrouter.ai/api/v1", api_key=api_key
    )

    segments = []
    orig_titles = []
    refs = []  # (obj, path, href)

    def walk(entries):
        for entry in entries:
            if isinstance(entry, (list, tuple)) and len(entry) == 2 and isinstance(entry[1], (list, tuple)):
                obj, children = entry
                label = getattr(obj, "title", None) or getattr(obj, "file_name", None) or ""
                href = getattr(obj, "href", None)
                segments.append(label)
                orig_titles.append(label)
                refs.append((obj, entry, href))
                walk(children)
            else:
                label = getattr(entry, "title", None) or getattr(entry, "file_name", None) or ""
                href = getattr(entry, "href", None)
                segments.append(label)
                orig_titles.append(label)
                refs.append((entry, entry, href))

    walk(book.toc)
    # Skip if empty or already translated?
    if not segments:
        return
    translations = []
    toc_log_in = f"{log_input_dir}/toc" if log_input_dir else None
    toc_log_out = f"{log_output_dir}/toc" if log_output_dir else None

    def context_for_href(href: Optional[str]) -> str:
        if not href:
            return ""
        file_part = href.split("#", 1)[0]
        item = book.get_item_with_href(file_part)
        if not item:
            return ""
        src = item.get_content()
        if not src:
            return ""
        BeautifulSoup = globals().get("BeautifulSoup")
        if not BeautifulSoup:
            return ""
        soup = BeautifulSoup(src, "html.parser")
        snippets = []
        # First heading text if present.
        heading = soup.find(["h1", "h2", "h3", "h4", "h5", "h6"])
        if heading:
            htext = " ".join(heading.get_text().split())
            if htext:
                snippets.append(f"Section heading: {htext}")
        # Gather first few block texts.
        for el in soup.find_all(["p", "div", "li"]):
            text = " ".join(el.get_text().split())
            if text:
                snippets.append(text)
            if len(snippets) >= 6:
                break
        return "\n".join(snippets)

    system_prompt = (
        f"You are a careful literary translator. Translate the table-of-contents title from {source_lang} to {target_lang}. "
        "Keep numbering/punctuation exactly as in the original title. Preserve casing style (do not auto Title Case if the source is sentence case). "
        "Use the provided context to disambiguate; if the context shows a heading/label that matches, copy that wording verbatim. "
        "Return only the translated title text, nothing else."
    )

    def heading_from_href(href: Optional[str]) -> str:
        if not href:
            return ""
        file_part = href.split("#", 1)[0]
        item = book.get_item_with_href(file_part)
        if not item:
            return ""
        src = item.get_content()
        if not src:
            return ""
        BeautifulSoup = globals().get("BeautifulSoup")
        if not BeautifulSoup:
            return ""
        soup = BeautifulSoup(src, "html.parser")
        heading = soup.find(["h1", "h2", "h3", "h4", "h5", "h6"])
        if heading:
            text = " ".join(heading.get_text().split())
            return text
        return ""

    for idx, (obj, _entry, href) in enumerate(refs):
        label = segments[idx]
        orig_label = orig_titles[idx]
        # Prefer deterministic heading from the linked section when available.
        heading_text = heading_from_href(href)
        if heading_text:
            try:
                obj.title = heading_text
            except Exception:
                try:
                    setattr(obj, "title", heading_text)
                except Exception:
                    pass
            translations.append(heading_text)
            continue

        ctx = context_for_href(href)
        user_parts = [
            f"Original title (Dutch): {orig_label}",
            f"Title to translate: {label}",
        ]
        if ctx:
            user_parts.append(f"Context paragraphs:\n{ctx}")
        user_parts.append(
            "If the context shows a heading/label that matches this title, reuse that wording verbatim (including numbering and casing). "
            "Otherwise translate the title plainly and keep numbering/punctuation/casing aligned to the source. Return only the title text."
        )
        user_content = "\n\n".join(user_parts)

        if client is None:
            translations.append(f"[stub toc] {label}")
            continue

        if toc_log_in:
            os.makedirs(toc_log_in, exist_ok=True)
            with open(os.path.join(toc_log_in, f"entry_{idx:04d}.txt"), "w", encoding="utf-8") as f:
                f.write(f"System:\n{system_prompt}\n\nUser:\n{user_content}\n")

        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
        )
        translated = response.choices[0].message.content.strip()
        translations.append(translated)

        if toc_log_out:
            os.makedirs(toc_log_out, exist_ok=True)
            with open(os.path.join(toc_log_out, f"entry_{idx:04d}.txt"), "w", encoding="utf-8") as f:
                f.write(translated)

    for (obj, _entry, _href), translated in zip(refs, translations):
        try:
            obj.title = translated
        except Exception:
            try:
                setattr(obj, "title", translated)
            except Exception:
                pass


def translate_epub(
    input_path: str,
    output_path: str,
    model: str,
    source_lang: str,
    target_lang: str,
    context_size: int = 12,
    batch_size: int = 52,
    max_retries: int = 1,
    dry_run: bool = False,
    log_input_dir: Optional[str] = None,
    log_output_dir: Optional[str] = None,
) -> None:
    """Translate an EPUB end-to-end while preserving structure and resources."""
    epub = _require(globals().get("epub"), "ebooklib", "pip install ebooklib")
    cache_in = os.path.join(log_input_dir or "input", Path(input_path).stem)
    cache_out = os.path.join(log_output_dir or "output", Path(input_path).stem)

    book = epub.read_epub(input_path)
    ebooklib = _require(globals().get("ebooklib"), "ebooklib", "pip install ebooklib")
    BeautifulSoup = _require(
        globals().get("BeautifulSoup"), "beautifulsoup4", "pip install beautifulsoup4"
    )
    NavigableString = _require(globals().get("NavigableString"), "beautifulsoup4", "pip install beautifulsoup4")
    Comment = _require(globals().get("Comment"), "beautifulsoup4", "pip install beautifulsoup4")
    Doctype = _require(globals().get("Doctype"), "beautifulsoup4", "pip install beautifulsoup4")
    ProcessingInstruction = _require(
        globals().get("ProcessingInstruction"), "beautifulsoup4", "pip install beautifulsoup4"
    )
    Declaration = _require(globals().get("Declaration"), "beautifulsoup4", "pip install beautifulsoup4")

    documents = list(book.get_items_of_type(ebooklib.ITEM_DOCUMENT))
    nav_items: List[object] = []
    if hasattr(ebooklib, "ITEM_NAV"):
        nav_items = list(book.get_items_of_type(ebooklib.ITEM_NAV))
    else:
        try:
            from ebooklib import epub as epub_module

            nav_items = [i for i in book.get_items() if isinstance(i, getattr(epub_module, "EpubNav", object))]
        except Exception:
            nav_items = []
    for nav in nav_items:
        if nav not in documents:
            documents.append(nav)
    # Include NCX (EPUB2) navigation files.
    ncx_items = [
        i
        for i in book.get_items()
        if getattr(i, "media_type", "") == "application/x-dtbncx+xml" or str(getattr(i, "file_name", "")).lower().endswith(".ncx")
    ]
    for ncx in ncx_items:
        if ncx not in documents:
            documents.append(ncx)
    original_docs = {item.file_name: item.get_content() for item in documents}
    if not documents:
        raise RuntimeError("No document items found in the source EPUB.")

    api_key = os.environ.get("OPENROUTER_KEY")
    offline_only = not api_key and not dry_run

    # Collect all visible text nodes across documents.
    node_refs: List[Tuple[object, str, str, str, object, object]] = []  # (node, leading, trailing, core, item, soup)
    for item in documents:
        parser = "xml" if str(getattr(item, "file_name", "")).lower().endswith(".ncx") else "html.parser"
        soup = BeautifulSoup(item.get_content(), parser)
        for node in soup.find_all(string=True):
            if not isinstance(node, NavigableString):
                continue
            parent = node.parent
            if isinstance(node, (Comment, Doctype, ProcessingInstruction, Declaration)):
                continue
            if parent is None or (hasattr(parent, "name") and parent.name in ("[document]",)):
                continue
            if parent and parent.name in ("script", "style"):
                continue
            if node.find_parent("head"):
                continue
            if parent and parent.name in ("html",):
                continue
            raw = str(node)
            if not raw.strip():
                continue
            leading = raw[: len(raw) - len(raw.lstrip())]
            trailing = raw[len(raw.rstrip()) :]
            core = raw.strip()
            node_refs.append((node, leading, trailing, core, item, soup))

    if not node_refs:
        raise RuntimeError("No visible text nodes found to translate.")

    segments = [core for (_, _, _, core, _, _) in node_refs]
    translations = _translate_segments(
        segments,
        model=model,
        api_key=api_key or "",
        source_lang=source_lang,
        target_lang=target_lang,
        context_size=context_size,
        batch_size=batch_size,
        max_retries=max_retries,
        dry_run=dry_run,
        offline_only=offline_only,
        log_input_dir=cache_in,
        log_output_dir=cache_out,
    )
    if len(translations) != len(segments):
        raise RuntimeError(
            f"Translation count mismatch: expected {len(segments)}, got {len(translations)}. "
            "Check input/output logs and rerun."
        )

    # Apply translations back to nodes and commit document content.
    by_item = {}
    for (node, leading, trailing, _core, item, soup), translated in zip(node_refs, translations):
        node.replace_with(f"{leading}{translated}{trailing}")
        by_item[item] = soup

    for item, soup in by_item.items():
        content_str = str(soup)
        item.set_content(content_str.encode("utf-8"))

    # Translate TOC labels so ebooklib-generated nav/NCX are also in English.
    _translate_toc_labels(
        book=book,
        model=model,
        api_key=api_key or "",
        source_lang=source_lang,
        target_lang=target_lang,
        context_size=context_size,
        batch_size=batch_size,
        max_retries=max_retries,
        dry_run=dry_run,
        offline_only=offline_only,
        log_input_dir=cache_in,
        log_output_dir=cache_out,
        original_docs=original_docs,
    )

    _build_translated_epub(book, output_path, original_docs)


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description="Translate an EPUB from source language to target language.")
    parser.add_argument("input", help="Path to source EPUB")
    parser.add_argument(
        "source_language",
        help="Source language name (e.g., Dutch)",
    )
    parser.add_argument(
        "target_language",
        help="Target language name (e.g., English)",
    )
    parser.add_argument(
        "output",
        nargs="?",
        default="output.epub",
        help="Path to save translated EPUB (default: output.epub)",
    )
    parser.add_argument(
        "--model",
        default="google/gemini-2.5-flash",
        help="OpenRouter model name (default: google/gemini-2.5-flash)",
    )
    parser.add_argument(
        "--context-size",
        type=int,
        default=12,
        help="How many paragraph pairs to keep in the rolling chat context",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=52,
        help="How many paragraphs to send per translation request",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Skip API calls and emit stub translations for testing the pipeline",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=1,
        help="Retries per batch when the model returns the wrong number of segments",
    )
    parser.add_argument(
        "--log-input-dir",
        default="input",
        help="Directory to write batch input prompts (set empty to disable)",
    )
    parser.add_argument(
        "--log-output-dir",
        default="output",
        help="Directory to write batch outputs (set empty to disable)",
    )
    args = parser.parse_args(argv)

    translate_epub(
        input_path=args.input,
        output_path=args.output,
        model=args.model,
        source_lang=args.source_language,
        target_lang=args.target_language,
        context_size=args.context_size,
        batch_size=args.batch_size,
        max_retries=args.max_retries,
        dry_run=args.dry_run,
        log_input_dir=args.log_input_dir or None,
        log_output_dir=args.log_output_dir or None,
    )
    print(f"Translated EPUB written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
