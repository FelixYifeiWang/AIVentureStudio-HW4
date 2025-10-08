"""
Felix Digital Twin (CrewAI)

Usage:
  python main.py --ask
  python main.py --instruction "Explain my background in 3 sentences"
  python main.py --zip

What it does:
- Runs a single, instruction-driven task (no modes or browsing).
- Prints the result and saves it to twin_response.md.
- Tracks which local tools were used and appends "Tools used: ..." to the output.
"""

from __future__ import annotations

import argparse
import io
import logging
import os
import sys
import textwrap
import time
import warnings
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from shutil import make_archive

from crewai import Agent, Task, Crew, Process
from crewai.tools import tool
import re, math

from pathlib import Path  # if not already imported
from voice_interface import record_wav, transcribe, speak

OUTPUT_FILE = "twin_response.md"

# -----------------------------
# Tool usage tracking
# -----------------------------
TOOL_USES: list[str] = []
def _record_tool_use(name: str) -> None:
    if name not in TOOL_USES:
        TOOL_USES.append(name)

# -----------------------------
# Logging
# -----------------------------
def quiet_logs() -> None:
    """Reduce noisy logs/warnings from dependencies."""
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    logging.basicConfig(level=logging.ERROR)
    for name in ("httpx", "urllib3", "requests", "openai", "litellm", "crewai", "telemetry", "asyncio"):
        logging.getLogger(name).setLevel(logging.CRITICAL)
    os.environ.setdefault("LITELLM_LOG", "ERROR")

# -----------------------------
# Context & style
# -----------------------------
FELIX_CONTEXT = textwrap.dedent("""
    ## About Felix (Felix Yifei Wang)
    - Education: 
      • Brown University (BS), Computer Science + Economics
      • Harvard University (MDE), Design Engineering (current)
    - Early Career:
      • Amazon SWE Intern — built a clearance data portal
      • AI Engineer @ FinTell (Series B, fintech)
      • PM + Engineer @ PixAI (Series A, gen-AI anime platform)
    - Startup 1: Undecimber — fashion brand themed around COVID-19
      • 1,000,000+ online views for a signature piece
      • $500,000+ ARR; personal revenue donated
    - 2022–early 2025: Founder & CEO @ Dreamin
      • Built an AI-powered game engine & creator platform
      • One of the most creative game creator communities
      • Backed by YC China, AWS, GGV Capital, Brown Venture Prize, and more
      • Acquired in early 2025
    - Hobbies: video games, podcasts, oil painting, squash
""").strip()

STYLE_GUIDE = textwrap.dedent("""
    ## Style Guide
    - Tone: plain, concise, down-to-earth, no fluff.
    - Prefer bullets and short paragraphs.
    - State assumptions briefly, then proceed.
    - Be specific and helpful; avoid generic filler.
""").strip()

# -----------------------------
# Agent & Task
# -----------------------------
def create_felix_agent() -> Agent:
    """Construct the agent with persona and local tools (no web access)."""
    backstory = (
        "You are Felix Yifei Wang's lightweight digital twin: an AI/game/design-savvy founder. "
        "You know Felix’s background (see Context) and speak in a plain, concise style. "
        "No web browsing—work only from the provided Context and the user's prompt."
    )
    return Agent(
        role="Felix Digital Twin",
        goal="Represent Felix authentically; produce tight, well-structured outputs without online search.",
        backstory=backstory,
        tools=[bullet_summarizer, extract_actions, quick_stats],
        verbose=True,            # show CrewAI run steps (stdout is cleaned later)
        allow_delegation=False,
    )

def create_instruction_task(agent: Agent, instruction: str) -> Task:
    """Wrap the user's instruction with context/style and write to OUTPUT_FILE."""
    description = textwrap.dedent(f"""
        Execute the INSTRUCTION below using ONLY the provided Context and Style. Do not browse the web.

        # INSTRUCTION
        {instruction}

        # Output Requirements
        - Follow the instruction precisely.
        - Keep tone and format aligned with the Style Guide.
        - Tool routing rules (strict):
          • Use at most ONE call per tool.
          • Use at most THREE tool calls total per instruction.
          • If tempted to call a tool again, STOP and produce the final answer.

        # Context
        {FELIX_CONTEXT}

        # Style
        {STYLE_GUIDE}
    """).strip()
    expected = "A single output that fulfills the instruction."
    return Task(description=description, agent=agent, output_file=OUTPUT_FILE, expected_output=expected)

# -----------------------------
# Environment check
# -----------------------------
def soft_env_check() -> None:
    """Warn if no API key is set; the agent still runs if your provider allows."""
    if not os.environ.get("OPENAI_API_KEY"):
        sys.stderr.write(
            "[note] OPENAI_API_KEY not found. Ensure your LLM provider is configured.\n"
            "[note] No online search is used.\n"
        )

# -----------------------------
# Tools (local, deterministic)
# -----------------------------
@tool("Bullet Summarizer")
def bullet_summarizer(text: str) -> str:
    """Summarize any text into up to 5 concise bullets. Use for TL;DR."""
    _record_tool_use("Bullet Summarizer")
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    bullets = []
    for s in sentences:
        s = s.strip()
        if s and len(bullets) < 5:
            bullets.append(f"- {s}")
    return "\n".join(bullets) if bullets else "- (no content)"

@tool("Action-Item Extractor")
def extract_actions(text: str) -> str:
    """Extract actionable to-dos from text. Returns a checklist with [ ]."""
    _record_tool_use("Action-Item Extractor")
    verbs = ("build","create","write","draft","email","summarize","research",
             "design","implement","fix","refactor","test","deploy","present",
             "document","review","schedule","follow up","ping","ask")
    out = []
    for line in (l.strip() for l in text.splitlines()):
        low = line.lower()
        if not line:
            continue
        if low.startswith(("todo", "- [ ]", "* [ ]")):
            out.append(f"[ ] {line.lstrip('-*[] ') }")
        elif any(low.startswith(v) for v in verbs):
            out.append(f"[ ] {line}")
    return "\n".join(out) if out else "[ ] (no clear action items)"

@tool("Quick Stats")
def quick_stats(text: str) -> str:
    """Return word count and estimated reading time (200 wpm)."""
    _record_tool_use("Quick Stats")
    words = re.findall(r"\w+", text)
    wc = len(words)
    minutes = max(1, math.ceil(wc/200))
    return f"words: {wc}\nest_read_time_min: {minutes}"

# -----------------------------
# Output handling
# -----------------------------
def _scrub_noise(text: str) -> str:
    """Remove common transient transport errors from captured logs."""
    bad = ("Connection reset by peer", "Connection aborted", "('Connection aborted.', ConnectionResetError")
    return "\n".join(line for line in text.splitlines() if not any(s in line for s in bad))

def kickoff_quiet_with_retry(crew: Crew, max_attempts: int = 3, base_sleep: float = 1.0):
    """
    Run crew.kickoff() with stdout/stderr capture and simple retry.
    Transport-noise lines are stripped before printing.
    """
    last_err = None
    for attempt in range(1, max_attempts + 1):
        buf_out, buf_err = io.StringIO(), io.StringIO()
        with redirect_stdout(buf_out), redirect_stderr(buf_err):
            try:
                result = crew.kickoff()
                out = _scrub_noise(buf_out.getvalue())
                err = _scrub_noise(buf_err.getvalue())
                if out:
                    sys.stdout.write(out)
                if err:
                    sys.stderr.write(err)
                return result
            except Exception as e:
                last_err = e
                err = _scrub_noise(buf_err.getvalue())
                if err:
                    sys.stderr.write(err + ("\n" if not err.endswith("\n") else ""))
                sys.stderr.write(f"[warn] kickoff attempt {attempt} failed: {type(e).__name__}\n")
                if attempt < max_attempts:
                    time.sleep(base_sleep * (2 ** (attempt - 1)))
    raise last_err

def zip_repo(zip_basename: str = "crewai_felix") -> str:
    """Create a zip of the current directory and return the path (without .zip)."""
    return make_archive(zip_basename, "zip", ".")

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Felix Digital Twin (CrewAI)")
    p.add_argument("--instruction", type=str, help="Instruction to execute")
    p.add_argument("--ask", action="store_true", help="Prompt for an instruction interactively")
    p.add_argument("--zip", action="store_true", help="Zip the repo after generation")
    p.add_argument("--voice", action="store_true", help="Run a voice chat loop (mic → STT → agent → TTS)")
    p.add_argument("--seconds", type=int, default=6, help="Mic recording length per turn (default: 6)")
    p.add_argument("--audio", type=str, help="Transcribe an existing audio file and run once")
    p.add_argument("--whisper", type=str, default="base", help="Whisper model size: tiny/base/small/medium/large")
    return p.parse_args()

def _is_exit(text: str) -> bool:
    # normalize: lowercase, strip whitespace/quotes, remove trailing punctuation
    t = text.strip().strip("\"'“”‘’").lower()
    t = re.sub(r"[.!?]+$", "", t)  # remove trailing sentence punctuation
    # also collapse internal non-letters to handle odd artifacts
    t_compact = re.sub(r"[^a-z]+", "", t)
    return (
        t in {"exit", "quit", "stop", "bye", "goodbye", "that's it", "thats it", "that's all", "thats all"}
        or t_compact in {"exit", "quit", "stop", "bye", "goodbye"}
    )

def run_voice_loop(args) -> None:
    """Simple voice loop: record → STT → agent → TTS."""
    quiet_logs()
    soft_env_check()
    felix = create_felix_agent()

    print("🎧 Voice mode. Say 'exit' to quit.\n")
    while True:
        wav = record_wav(seconds=args.seconds)
        user_text = transcribe(wav, model_size=args.whisper)

        if not user_text:
            print("…no speech detected, try again.")
            continue
        if _is_exit(user_text):
            print("👋 Bye!")
            break

        # Reuse your existing task path that writes to twin_response.md
        task = create_instruction_task(felix, user_text)
        crew = Crew(agents=[felix], tasks=[task], process=Process.sequential, verbose=True)
        _ = kickoff_quiet_with_retry(crew, max_attempts=3, base_sleep=1.0)

        # Read the agent's output from the same file your HW1 uses
        if Path(OUTPUT_FILE).exists():
            content = Path(OUTPUT_FILE).read_text(encoding="utf-8")
            # For speech, strip any trailing "Tools used: ..." footer
            spoken_reply = content.split("Tools used:")[0].strip()
            print(f"\n🗣️ Agent reply:\n{spoken_reply}\n")
            speak(spoken_reply)
        else:
            print("✗ No output file found; try again.")


# -----------------------------
# Main
# -----------------------------
def main() -> None:
    quiet_logs()
    args = parse_args()
    soft_env_check()

    if args.voice:
        return run_voice_loop(args)

    if args.audio:
        # One-shot: transcribe a file, run once, speak once
        user_text = transcribe(args.audio, model_size=args.whisper)
        if not user_text:
            print("✗ Empty transcript.")
            return
        felix = create_felix_agent()
        task = create_instruction_task(felix, user_text)
        crew = Crew(agents=[felix], tasks=[task], process=Process.sequential, verbose=True)
        _ = kickoff_quiet_with_retry(crew, max_attempts=3, base_sleep=1.0)
        if Path(OUTPUT_FILE).exists():
            content = Path(OUTPUT_FILE).read_text(encoding="utf-8")
            spoken_reply = content.split("Tools used:")[0].strip()
            print(f"\n🗣️ Agent reply:\n{spoken_reply}\n")
            speak(spoken_reply)
        return

    instruction = args.instruction
    if args.ask or not instruction:
        # Prompt if no instruction was provided
        try:
            instruction = (instruction or input(
                "👋 Hi, I'm Felix's digital twin — how can I help?\n"
                "(e.g., 'Explain my background in 3 sentences')\n> "
            ).strip())
        except EOFError:
            instruction = ""
        if not instruction:
            instruction = "Explain my background in 3 sentences"

    try:
        felix = create_felix_agent()
        task = create_instruction_task(felix, instruction)
        crew = Crew(agents=[felix], tasks=[task], process=Process.sequential, verbose=True)

        _ = kickoff_quiet_with_retry(crew, max_attempts=3, base_sleep=1.0)

        # Print and save result (+ append tool usage footer)
        print("\n=== Output (printed) ===")
        if Path(OUTPUT_FILE).exists():
            content = Path(OUTPUT_FILE).read_text(encoding="utf-8")
            tool_line = "Tools used: " + (", ".join(TOOL_USES) if TOOL_USES else "none")
            if not content.rstrip().endswith(tool_line):
                content = content.rstrip() + "\n\n" + tool_line + "\n"
                Path(OUTPUT_FILE).write_text(content, encoding="utf-8")
            print(content)
            print(f"\n✓ Saved to {OUTPUT_FILE} ({Path(OUTPUT_FILE).stat().st_size} bytes)")
        else:
            print("✗ Output file missing")

        if args.zip:
            print(f"✓ Zip created: {zip_repo('crewai_felix')}")
    except Exception as e:
        sys.stderr.write(f"[error] {type(e).__name__}: {e}\n")

if __name__ == "__main__":
    main()
