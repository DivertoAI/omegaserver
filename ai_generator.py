#!/usr/bin/env python3
# AI-First App Generator (Anthropic)
# - Uses Anthropic models to plan architecture, plan files, generate code, and heal.
# - Exits if ANTHROPIC_API_KEY is missing or if AI calls fail (strict AI mode).
# - Minimal local validation; optional healing pass.

import os
import sys
import json
import re
import ast
import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import anthropic  # type: ignore
except Exception:
    anthropic = None

try:
    from dotenv import load_dotenv  # type: ignore
except Exception:
    def load_dotenv() -> None:
        return None

load_dotenv()

# ==============================
# Config & Utilities
# ==============================

@dataclass
class Config:
    app_name: str
    description: str
    output_dir: Path = Path("generated_app")

    # Model preferences (requested); will be mapped to available names if needed
    planning_model: str = "claude-opus-4-20250514"          # user-preferred (may not exist)
    generation_model: str = "claude-sonnet-4-5-20250929"    # user-preferred (may not exist)

    # Pragmatic fallbacks known to be widely available
    fallback_planning_model: str = "claude-3-5-sonnet-20240620"
    fallback_generation_model: str = "claude-3-5-sonnet-20240620"

    temperature: float = 0.2
    max_tokens: int = 8000

    # File planning
    min_files: int = 80
    max_files: int = 200
    batch_size: int = 6

    # Healing
    do_heal: bool = True
    heal_planner_model: str = "claude-opus-4-20250514"
    heal_generation_model: str = "claude-sonnet-4-5-20250929"
    fallback_heal_planner_model: str = "claude-3-5-sonnet-20240620"
    fallback_heal_generation_model: str = "claude-3-5-sonnet-20240620"

    # Strict AI mode: if AI calls fail, abort (no manual scaffolding)
    strict_ai: bool = True


def eprint(*args: Any, **kwargs: Any) -> None:
    print(*args, file=sys.stderr, **kwargs)


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _extract_json(text: str) -> Optional[Any]:
    if not text:
        return None
    # code block
    m = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    if m:
        t = m.group(1).strip()
        try:
            return json.loads(t)
        except Exception:
            pass
    # direct parse
    try:
        return json.loads(text)
    except Exception:
        pass
    # fallback: find largest {...} or [...] span
    # simple bracket matcher
    def find_brackets(s: str, open_ch: str, close_ch: str) -> Optional[str]:
        start = s.find(open_ch)
        if start == -1:
            return None
        depth = 0
        for i in range(start, len(s)):
            c = s[i]
            if c == open_ch:
                depth += 1
            elif c == close_ch:
                depth -= 1
                if depth == 0:
                    return s[start:i+1]
        return None
    for br in [("{", "}"), ("[", "]")]:
        span = find_brackets(text, br[0], br[1])
        if span:
            try:
                return json.loads(span)
            except Exception:
                continue
    return None

# Helper: Extract top-level JSON array from text (for robust file planning parsing)

def _extract_json_array(text: str) -> Optional[List[Any]]:
    """
    Try to extract a top-level JSON array from text.
    Returns the list if successful, else None.
    """
    if not text:
        return None
    # Look for fenced code block first
    m = re.search(r"```(?:json)?\s*(\[[\s\S]*?\])\s*```", text)
    if m:
        block = m.group(1).strip()
        try:
            data = json.loads(block)
            if isinstance(data, list):
                return data
        except Exception:
            pass
    # Bracket matching to find first top-level JSON array
    start = text.find("[")
    if start == -1:
        return None
    depth = 0
    for i in range(start, len(text)):
        c = text[i]
        if c == "[":
            depth += 1
        elif c == "]":
            depth -= 1
            if depth == 0:
                frag = text[start:i+1]
                try:
                    data = json.loads(frag)
                    if isinstance(data, list):
                        return data
                except Exception:
                    return None
    return None

# Fallback: salvage a list of JSON objects from (possibly truncated) text
def _salvage_json_object_array(text: str) -> List[Dict[str, Any]]:
    """
    Scan the text and extract balanced JSON object snippets `{...}` as a list.
    Useful when the model returns a huge fenced array that is truncated or lacks the closing bracket.
    Returns an empty list if nothing valid is found.
    """
    items: List[Dict[str, Any]] = []
    if not text:
        return items
    # Focus on content after the first '[' if present, to skip prose/prefix
    start = text.find("[")
    s = text[start + 1:] if start != -1 else text
    i = 0
    n = len(s)
    while i < n:
        if s[i] == "{":
            depth = 1
            j = i + 1
            while j < n and depth > 0:
                ch = s[j]
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                j += 1
            snippet = s[i:j]
            try:
                obj = json.loads(snippet)
                if isinstance(obj, dict):
                    items.append(obj)
            except Exception:
                pass
            i = j
        else:
            i += 1
    return items


# ==============================
# Prompts
# ==============================

ARCH_PLANNING_PROMPT = """You are a principal software architect for a Flutter + FastAPI product.
Create a DETAILED architecture spec as JSON. Include:
- app_metadata: name, domain, complexity, estimated_files, description
- backend: models (8-15 with fields & relationships), api_endpoints (20-40 CRUD & auth), features
- frontend: screens (10-20 with routes & requirements), state_management, navigation, features
- integrations: infer from description (Stripe if payment), websockets if chat
- deployment: database, hosting, CI/CD hints

Return JSON ONLY.
APP DESCRIPTION:
{description}
"""

FILE_PLANNING_PROMPT = """You are a release tech lead. Based on this architecture, output a COMPREHENSIVE file plan as a JSON array of at least {min_files} items and at most {max_files}.
Each item:
- path (relative)
- type: python|dart|yaml|json|md|dockerfile|txt
- purpose
- deps: array of related paths
- priority: integer (1 = highest)

Architecture:
{arch_json}
"""

FILE_GENERATION_PROMPT = """You are a senior engineer. Generate COMPLETE production-ready code for a single file.

FILE:
- path: {path}
- type: {ftype}
- purpose: {purpose}
- deps: {deps}

ARCHITECTURE CONTEXT:
{arch_context}

REQUIREMENTS:
- Return ONLY the complete file content (no fences, no Markdown)
- Include all imports and types
- For Python: FastAPI/SQLAlchemy best practices; Pydantic v2
- For Dart: Flutter (+ Riverpod if needed); idiomatic null-safety
- Implement real logic where feasible; if external deps are in deps, assume they exist
- Add comments for non-trivial logic
"""

HEALING_PLANNER_PROMPT = """You are a HEALING PLANNER. Given architecture and a list of validation errors, output JSON with edits.

Input:
[ARCHITECTURE]
{arch_json}

[ERRORS]
{errors}

Return JSON:
{{
  "files": [
    {{"path": "relative/path", "edits": ["short imperative edit #1", "short edit #2"]}}
  ]
}}
"""

HEAL_FILE_PROMPT = """You are a code mechanic. Apply edits to the given file to resolve issues.

PATH: {path}

EDITS (apply minimally, keep style):
{edits}

CURRENT CONTENT:
```
{content}
```

Return JSON ONLY:
{{
  "path": "{path}",
  "content": "<FULL UPDATED FILE CONTENT>"
}}
"""


# ==============================
# Anthropic Client Wrapper
# ==============================

class AnthropicClient:
    def __init__(self, cfg: Config):
        if anthropic is None:
            raise RuntimeError("anthropic package not installed. `pip install anthropic python-dotenv`")
        key = os.getenv("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError("ANTHROPIC_API_KEY is required. Export it before running.")
        self.client = anthropic.Anthropic(api_key=key)
        self.cfg = cfg

    def _call(self, prompt: str, *, pref_model: str, fallback_model: str, temperature: float = 0.2, max_tokens: int = 8000) -> str:
        """
        Try preferred model; if Anthropic returns not_found/invalid, retry with fallback.
        """
        models_to_try = [pref_model, fallback_model] if pref_model != fallback_model else [fallback_model]
        last_err = None
        for model in models_to_try:
            try:
                resp = self.client.messages.create(
                    model=model,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    messages=[{"role": "user", "content": prompt}],
                )
                text = ""
                for blk in (resp.content or []):
                    if hasattr(blk, "text"):
                        text += blk.text
                return text.strip()
            except Exception as e:
                last_err = e
                continue
        raise RuntimeError(f"Anthropic call failed: {last_err}")

    # API calls
    def plan_architecture(self, description: str) -> Dict[str, Any]:
        prompt = ARCH_PLANNING_PROMPT.format(description=description)
        text = self._call(prompt, pref_model=self.cfg.planning_model, fallback_model=self.cfg.fallback_planning_model, temperature=self.cfg.temperature, max_tokens=self.cfg.max_tokens)
        data = _extract_json(text)
        if not isinstance(data, dict):
            raise RuntimeError("Architecture planning did not return valid JSON.")
        return data

    def plan_files(self, arch: Dict[str, Any]) -> List[Dict[str, Any]]:
        arch_json = json.dumps(arch, indent=2)
        prompt = FILE_PLANNING_PROMPT.format(min_files=self.cfg.min_files, max_files=self.cfg.max_files, arch_json=arch_json)
        text = self._call(prompt, pref_model=self.cfg.planning_model, fallback_model=self.cfg.fallback_planning_model, temperature=self.cfg.temperature, max_tokens=self.cfg.max_tokens)

        # Save raw for debugging
        try:
            write_text(self.cfg.output_dir / ".logs" / "file_planning_raw.txt", text)
        except Exception:
            pass

        data = _extract_json(text)
        files: List[Dict[str, Any]] = []

        if isinstance(data, list):
            files = data
        elif isinstance(data, dict):
            # Common escape hatch: some models wrap the array as {"files": [...]}
            wrapped = data.get("files")
            if isinstance(wrapped, list):
                files = wrapped
            else:
                # Try to salvage a top-level array from the raw text
                arr = _extract_json_array(text)
                if isinstance(arr, list):
                    files = arr
        else:
            # Last attempt: look for any array in the raw text
            arr = _extract_json_array(text)
            if isinstance(arr, list):
                files = arr

        # Last-ditch salvage: collect balanced JSON objects and treat as array
        if not files:
            salvage = _salvage_json_object_array(text)
            if salvage:
                files = salvage
                try:
                    write_text(self.cfg.output_dir / ".logs" / "file_planning_salvaged.json", json.dumps(files, indent=2))
                except Exception:
                    pass

        if not files:
            snippet = (text or "")[:400].replace("\n", "\\n")
            raise RuntimeError(f"File planning did not return a JSON array. Raw snippet: {snippet}")

        return files

    def generate_file(self, arch: Dict[str, Any], item: Dict[str, Any]) -> str:
        arch_context = json.dumps(arch, indent=2)[:2500]
        prompt = FILE_GENERATION_PROMPT.format(
            path=item.get("path", ""),
            ftype=item.get("type", ""),
            purpose=item.get("purpose", ""),
            deps=json.dumps(item.get("deps", item.get("dependencies", []))),
            arch_context=arch_context,
        )
        text = self._call(prompt, pref_model=self.cfg.generation_model, fallback_model=self.cfg.fallback_generation_model, temperature=0.1, max_tokens=self.cfg.max_tokens)
        # Strip any accidental fences
        if text.startswith("```"):
            parts = text.split("\n")
            if len(parts) > 2:
                text = "\n".join(parts[1:-1])
        return text

    def healing_plan(self, arch: Dict[str, Any], errors: str) -> Dict[str, Any]:
        prompt = HEALING_PLANNER_PROMPT.format(arch_json=json.dumps(arch, indent=2), errors=errors[:6000])
        text = self._call(prompt, pref_model=self.cfg.heal_planner_model, fallback_model=self.cfg.fallback_heal_planner_model, temperature=0.0, max_tokens=self.cfg.max_tokens)
        data = _extract_json(text)
        if not isinstance(data, dict):
            return {"files": []}
        return data

    def heal_file(self, path: str, content: str, edits: List[str]) -> str:
        prompt = HEAL_FILE_PROMPT.format(path=path, content=content, edits="\n".join(f"- {e}" for e in edits))
        text = self._call(prompt, pref_model=self.cfg.heal_generation_model, fallback_model=self.cfg.fallback_heal_generation_model, temperature=0.0, max_tokens=self.cfg.max_tokens)
        data = _extract_json(text)
        if isinstance(data, dict) and data.get("content"):
            return data["content"]
        # fallback: maybe the model returned raw code
        if text.startswith("```"):
            parts = text.split("\n")
            if len(parts) > 2:
                return "\n".join(parts[1:-1])
        return text


# ==============================
# Validation
# ==============================

def validate_python_syntax(code: str) -> Tuple[bool, Optional[str]]:
    try:
        ast.parse(code)
        return True, None
    except SyntaxError as e:
        return False, f"{e.__class__.__name__}: {e}"


def validate_dart_heuristic(code: str) -> Tuple[bool, Optional[str]]:
    if "class " in code or "void main" in code or "Widget build" in code:
        return True, None
    return False, "Dart heuristic: expected a class or a main entry point."


def validate_file(path: str, code: str) -> Tuple[bool, Optional[str]]:
    if path.endswith(".py"):
        return validate_python_syntax(code)
    if path.endswith(".dart"):
        return validate_dart_heuristic(code)
    return True, None


# ==============================
# Generator
# ==============================

class AIFirstGenerator:
    def __init__(self, cfg: Config):
        if anthropic is None:
            raise RuntimeError("anthropic package is required.")
        self.cfg = cfg
        self.client = AnthropicClient(cfg)
        ensure_dir(cfg.output_dir / ".logs")

    async def run(self) -> None:
        print("=" * 70)
        print(f"🤖 AI-FIRST APP GENERATOR - {self.cfg.app_name}")
        print("   Uses Anthropic for planning, files, code, and healing")
        print("=" * 70)

        # Phase 1: Architecture
        print("\n" + "=" * 70)
        print("📋 PHASE 1: ARCHITECTURE")
        print("=" * 70)
        arch = self.client.plan_architecture(self.cfg.description)
        write_text(self.cfg.output_dir / ".logs" / "architecture.json", json.dumps(arch, indent=2))
        print("  ✓ Architecture planned")

        # Phase 2: File Plan
        print("\n" + "=" * 70)
        print("📂 PHASE 2: FILE PLAN")
        print("=" * 70)
        plan = self.client.plan_files(arch)
        # normalize keys
        normalized: List[Dict[str, Any]] = []
        for it in plan:
            normalized.append({
                "path": it.get("path") or it.get("file") or "",
                "type": it.get("type") or "text",
                "purpose": it.get("purpose") or "",
                "deps": it.get("deps") or it.get("dependencies") or [],
                "priority": it.get("priority", 999)
            })
        # bounds & sort
        normalized = [x for x in normalized if x["path"]]
        normalized = normalized[: self.cfg.max_files]
        normalized.sort(key=lambda x: x["priority"])
        if len(normalized) < self.cfg.min_files and self.cfg.strict_ai:
            raise RuntimeError(f"Planner returned only {len(normalized)} files (< min_files).")
        write_text(self.cfg.output_dir / ".logs" / "file_plan.json", json.dumps(normalized, indent=2))
        print(f"  ✓ File plan: {len(normalized)} files")

        # Phase 3: Generation (batched)
        print("\n" + "=" * 70)
        print("📝 PHASE 3: GENERATION")
        print("=" * 70)
        errors: List[str] = []
        for i in range(0, len(normalized), self.cfg.batch_size):
            batch = normalized[i:i+self.cfg.batch_size]
            print(f"\n  • Generating batch {i//self.cfg.batch_size + 1} ({len(batch)} files)")
            for item in batch:
                rel = item["path"]
                try:
                    code = self.client.generate_file(arch, item)
                    ok, err = validate_file(rel, code)
                    if not ok and err:
                        errors.append(f"{rel}: {err}")
                    write_text(self.cfg.output_dir / rel, code)
                    print(f"    - {rel}")
                except Exception as e:
                    if self.cfg.strict_ai:
                        raise
                    errors.append(f"{rel}: generation error: {e}")

        # Phase 4: Healing (optional)
        if self.cfg.do_heal and errors:
            print("\n" + "=" * 70)
            print("🛠️  PHASE 4: HEALING (planner → targeted edits)")
            print("=" * 70)
            errs_text = "\n".join(errors[:200])
            plan_edits = self.client.healing_plan(arch, errs_text)
            edited = 0
            for f in plan_edits.get("files", []):
                path = f.get("path")
                edits = f.get("edits", [])
                if not path or not edits:
                    continue
                full = self.cfg.output_dir / path
                if not full.exists():
                    continue
                cur = full.read_text(encoding="utf-8")
                try:
                    new_content = self.client.heal_file(path, cur, edits)
                    ok, _ = validate_file(path, new_content)
                    if ok:
                        write_text(full, new_content)
                        edited += 1
                except Exception:
                    continue
            print(f"  ✓ Healed files: {edited}")

        # Summary
        print("\n" + "=" * 70)
        print("🎉 DONE")
        print("=" * 70)
        print(f"📂 Output: {self.cfg.output_dir.resolve()}")

# ==============================
# CLI
# ==============================

def parse_args(argv: List[str]) -> Dict[str, Any]:
    import argparse
    ap = argparse.ArgumentParser(description="AI-First App Generator (Anthropic)")
    ap.add_argument("--app-name", required=True, help="Application name")
    ap.add_argument("--output", default="generated_app", help="Output directory")
    ap.add_argument("--min-files", type=int, default=80, help="Minimum files to plan")
    ap.add_argument("--max-files", type=int, default=200, help="Maximum files to plan")
    ap.add_argument("--batch-size", type=int, default=6, help="Files per generation batch")
    ap.add_argument("--no-heal", action="store_true", help="Disable healing phase")

    # Override models if desired
    ap.add_argument("--planning-model", default=None)
    ap.add_argument("--generation-model", default=None)
    ap.add_argument("--heal-planner-model", default=None)
    ap.add_argument("--heal-generation-model", default=None)

    # Strict AI (abort on failures; no local scaffolding)
    ap.add_argument("--strict-ai", action="store_true", help="Abort if AI calls fail (default)")
    ap.add_argument("--allow-fallback", action="store_true", help="Allow non-AI fallback (not recommended)")

    args = ap.parse_args(argv)

    return {
        "app_name": args.app_name,
        "output_dir": Path(args.output),
        "min_files": args.min_files,
        "max_files": args.max_files,
        "batch_size": args.batch_size,
        "do_heal": not args.no_heal,
        "planning_model": args.planning_model,
        "generation_model": args.generation_model,
        "heal_planner_model": args.heal_planner_model,
        "heal_generation_model": args.heal_generation_model,
        "strict_ai": True if args.strict_ai or not args.allow_fallback else False,
    }


async def main_async() -> None:
    args = parse_args(sys.argv[1:])
    desc_lines: List[str] = []
    print("=" * 70)
    print("🤖 AI-FIRST APP GENERATOR")
    print("   Anthropic-powered")
    print("=" * 70)
    print("📝 Describe your app (Ctrl+D to end):")
    try:
        while True:
            line = input()
            desc_lines.append(line)
    except EOFError:
        pass
    description = "\n".join(desc_lines).strip()
    if not description:
        print("❌ No description provided")
        sys.exit(1)

    cfg = Config(
        app_name=args["app_name"],
        description=description,
        output_dir=args["output_dir"],
        min_files=args["min_files"],
        max_files=args["max_files"],
        batch_size=args["batch_size"],
        do_heal=args["do_heal"],
        strict_ai=args["strict_ai"],
    )

    # Apply model overrides if provided
    if args.get("planning_model"):
        cfg.planning_model = args["planning_model"]
    if args.get("generation_model"):
        cfg.generation_model = args["generation_model"]
    if args.get("heal_planner_model"):
        cfg.heal_planner_model = args["heal_planner_model"]
    if args.get("heal_generation_model"):
        cfg.heal_generation_model = args["heal_generation_model"]

    gen = AIFirstGenerator(cfg)
    await gen.run()


def main() -> None:
    try:
        asyncio.run(main_async())
    except KeyboardInterrupt:
        print("\nInterrupted.")
        sys.exit(130)


if __name__ == "__main__":
    main()
