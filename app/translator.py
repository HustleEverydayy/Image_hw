import logging
import os
import re
import requests
from typing import Protocol, runtime_checkable

logger = logging.getLogger(__name__)

LANG_NAMES = {
    "zh-TW": "Traditional Chinese (Taiwan)",
    "zh":    "Simplified Chinese",
    "en":    "English",
    "ja":    "Japanese",
    "fr":    "French",
    "de":    "German",
    "es":    "Spanish",
    "ko":    "Korean",
}

# Strict prompt: explicit delimiters, no backticks/braces, named TRANSLATION: line so we can strip it
PROMPT_TEMPLATE = """\
Translate the following text into {lang_name}. Output ONLY the translation, no quotes, no punctuation marks like ");" or "!}}", no explanations.

SOURCE TEXT:
{text}

TRANSLATION:"""

MAX_LENGTH_RATIO = 3.0

# Patterns that indicate the LLM leaked code / prompt fragments.
# Matches tails like: !");  !"}  !!");}}  ";}  ");  !}
# Requires at least one bracket/quote char so we don't strip valid English "!".
_JUNK_TAIL = re.compile("[!]*\\s*[\"')}\\]]+[;!}\\]\"'\\s]*$")
_JUNK_PREFIX = re.compile("^[\\s\"'({\\[:\\-*>.!);},\\u00b7]+")
_TRANSLATION_LABEL = re.compile(r"^TRANSLATION\s*:\s*", re.IGNORECASE)


def _clean_translation(raw: str, source: str) -> str:
    text = raw.strip()
    # Strip echoed label
    text = _TRANSLATION_LABEL.sub("", text).strip()
    # Strip surrounding matching quotes (one pass)
    for open_q, close_q in (('"', '"'), ("'", "'"), ("「", "」"), ("『", "』"),
                             (""", """), ("'", "'")):
        if text.startswith(open_q) and text.endswith(close_q) and len(text) >= 2:
            text = text[1:-1].strip()
    # Strip trailing code-like junk: "); !}; "} !!"); etc.
    # Requires bracket/quote present so lone trailing ! in English is preserved.
    text = _JUNK_TAIL.sub("", text).strip()
    text = _JUNK_PREFIX.sub("", text).strip()
    # Remove TRANSLATION: if it appears mid-string (LLM sometimes re-prints it)
    text = _TRANSLATION_LABEL.sub("", text).strip()
    return text if text else source


def _call_ollama(base_url: str, model: str, prompt: str, timeout: int = 120) -> str:
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0, "top_p": 0.95},
    }
    r = requests.post(f"{base_url}/api/generate", json=payload, timeout=timeout)
    r.raise_for_status()
    return r.json().get("response", "").strip()


@runtime_checkable
class Translator(Protocol):
    def translate(self, text: str, target: str, source: str | None = None,
                  extra_instruction: str | None = None) -> str: ...


class OllamaTranslator:
    def __init__(self, model: str = "qwen2.5:7b-instruct", base_url: str = "http://localhost:11434"):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self._cache: dict[tuple, str] = {}

    def _is_available(self) -> bool:
        try:
            r = requests.get(f"{self.base_url}/api/tags", timeout=3)
            return r.status_code == 200
        except Exception:
            return False

    def _raw_translate(self, text: str, lang_name: str,
                        extra_instruction: str | None = None) -> str:
        prompt = PROMPT_TEMPLATE.format(lang_name=lang_name, text=text)
        if extra_instruction:
            # Insert the extra instruction between the header and source text
            header, rest = prompt.split("\n\nSOURCE TEXT:", 1)
            prompt = f"{header}\n{extra_instruction}\n\nSOURCE TEXT:{rest}"
        return _call_ollama(self.base_url, self.model, prompt)

    def translate(self, text: str, target: str, source: str | None = None,
                  extra_instruction: str | None = None) -> str:
        key = (text, source, target, extra_instruction)
        if key in self._cache:
            return self._cache[key]

        lang_name = LANG_NAMES.get(target, target)
        try:
            raw = self._raw_translate(text, lang_name, extra_instruction)
            result = _clean_translation(raw, text)

            # Length guard: if output is suspiciously long, retry once
            if len(result) > len(text) * MAX_LENGTH_RATIO:
                logger.warning("Translation too long (%d > %d*3), retrying: %r",
                               len(result), len(text), result[:60])
                raw2 = self._raw_translate(text, lang_name, extra_instruction)
                result2 = _clean_translation(raw2, text)
                if len(result2) <= len(text) * MAX_LENGTH_RATIO:
                    result = result2
                else:
                    logger.warning("Retry also too long, falling back to original text")
                    result = text

        except Exception as e:
            logger.warning("Ollama translation failed: %s", e)
            result = text

        self._cache[key] = result
        return result


class HFTranslator:
    """Fallback using HuggingFace transformers with Qwen2.5 or any seq2seq model."""

    def __init__(self, model_name: str = "Qwen/Qwen2.5-7B-Instruct"):
        self.model_name = model_name
        self._pipe = None
        self._cache: dict[tuple, str] = {}

    def _load(self):
        if self._pipe is not None:
            return
        from transformers import pipeline
        import torch
        device = 0 if torch.cuda.is_available() else -1
        self._pipe = pipeline(
            "text-generation",
            model=self.model_name,
            device=device,
            torch_dtype="auto",
        )

    def translate(self, text: str, target: str, source: str | None = None,
                  extra_instruction: str | None = None) -> str:
        key = (text, source, target)
        if key in self._cache:
            return self._cache[key]
        self._load()
        lang_name = LANG_NAMES.get(target, target)
        prompt = PROMPT_TEMPLATE.format(lang_name=lang_name, text=text)
        out = self._pipe(prompt, max_new_tokens=256, do_sample=False)
        generated = out[0]["generated_text"]
        raw = generated[len(prompt):].strip()
        result = _clean_translation(raw, text)
        if len(result) > len(text) * MAX_LENGTH_RATIO:
            result = text
        self._cache[key] = result
        return result


class ArgosTranslator:
    """Lightweight fallback using argostranslate (offline, no GPU needed)."""

    def __init__(self):
        self._cache: dict[tuple, str] = {}
        self._installed = False

    def _ensure_installed(self, source: str, target: str):
        if self._installed:
            return
        try:
            from argostranslate import package
            package.update_package_index()
            available = package.get_available_packages()
            pkg = next(
                (p for p in available if p.from_code == (source or "fr") and p.to_code == target[:2]),
                None,
            )
            if pkg:
                package.install_from_path(pkg.download())
            self._installed = True
        except Exception as e:
            logger.warning("ArgosTranslate setup failed: %s", e)

    def translate(self, text: str, target: str, source: str | None = None,
                  extra_instruction: str | None = None) -> str:
        key = (text, source, target)
        if key in self._cache:
            return self._cache[key]
        src = source or "fr"
        tgt = target[:2]
        self._ensure_installed(src, tgt)
        try:
            from argostranslate import translate as argtrans
            langs = argtrans.get_installed_languages()
            src_lang = next((l for l in langs if l.code == src), None)
            tgt_lang = next((l for l in langs if l.code == tgt), None)
            if src_lang and tgt_lang:
                translation = src_lang.get_translation(tgt_lang)
                result = translation.translate(text)
            else:
                result = text
        except Exception as e:
            logger.warning("ArgosTranslate failed: %s", e)
            result = text
        self._cache[key] = result
        return result


def get_translator() -> Translator:
    """Return the best available translator."""
    ollama = OllamaTranslator()
    if ollama._is_available():
        logger.info("Using Ollama translator (qwen2.5:7b-instruct)")
        return ollama
    try:
        import transformers  # noqa
        logger.info("Ollama not available; using HF transformers fallback")
        return HFTranslator()
    except ImportError:
        pass
    logger.info("Falling back to ArgosTranslate")
    return ArgosTranslator()
