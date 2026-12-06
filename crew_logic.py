"""
Researcher -> Writer -> Reviewer workflow built with CrewAI.

Agents   : Researcher, Writer, Reviewer (each with role, goal, backstory)
Tasks    : research_task, writing_task, review_task (each with expected_output)
Process  : Sequential
Context  : Writer receives Researcher output; Reviewer receives BOTH earlier outputs
LLM      : Local Ollama model via crewai.LLM
"""
import os

# Keep CrewAI quiet / offline-friendly (set before importing crewai)
os.environ.setdefault("OTEL_SDK_DISABLED", "true")
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")

import requests
from crewai import Agent, Crew, LLM, Process, Task

DEFAULT_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
DEFAULT_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5-coder:3b")


# --------------------------------------------------------------------------
# Custom exceptions (so the UI can show friendly messages)
# --------------------------------------------------------------------------
class MissingTopicError(ValueError):
    """Raised when the user supplies an empty / invalid topic."""


class ModelConnectionError(RuntimeError):
    """Raised when Ollama is unreachable or the model is not available."""


# --------------------------------------------------------------------------
# Validation helpers
# --------------------------------------------------------------------------
def validate_topic(topic: str) -> str:
    if topic is None or not topic.strip():
        raise MissingTopicError("Please enter a research topic before running the crew.")
    topic = " ".join(topic.split())
    if len(topic) < 3:
        raise MissingTopicError("The topic is too short. Please enter at least 3 characters.")
    return topic


def check_ollama(model: str = DEFAULT_MODEL, base_url: str = DEFAULT_BASE_URL) -> None:
    """Verify the Ollama server is running and the requested model is pulled."""
    try:
        resp = requests.get(f"{base_url}/api/tags", timeout=5)
        resp.raise_for_status()
    except requests.exceptions.ConnectionError:
        raise ModelConnectionError(
            f"Cannot connect to Ollama at {base_url}. "
            "Start it with `ollama serve` (or open the Ollama app) and try again."
        )
    except requests.exceptions.Timeout:
        raise ModelConnectionError(f"Connection to Ollama at {base_url} timed out.")
    except requests.exceptions.RequestException as exc:
        raise ModelConnectionError(f"Ollama returned an error: {exc}")

    installed = [m.get("name", "") for m in resp.json().get("models", [])]
    wanted = model.split(":")[0]
    if not any(name == model or name.split(":")[0] == wanted for name in installed):
        available = ", ".join(installed) if installed else "none"
        raise ModelConnectionError(
            f"Model '{model}' is not available locally (installed: {available}). "
            f"Run `ollama pull {model}` first."
        )


# --------------------------------------------------------------------------
# Crew construction
# --------------------------------------------------------------------------
def build_llm(model: str = DEFAULT_MODEL, base_url: str = DEFAULT_BASE_URL) -> LLM:
    return LLM(model=f"ollama/{model}", base_url=base_url, temperature=0.4)


def build_crew(topic: str, llm: LLM) -> Crew:
    # ---------------- Agents ----------------
    researcher = Agent(
        role="Senior Research Analyst",
        goal=f"Gather accurate, well-organised evidence about '{topic}' and "
             "prepare a concise evidence brief.",
        backstory=(
            "You are a meticulous research analyst with years of experience "
            "in literature reviews and fact-finding. You separate verified facts "
            "from assumptions, note where evidence is uncertain, and never invent "
            "statistics, sources or quotes."
        ),
        llm=llm,
        allow_delegation=False,
        verbose=True,
    )

    writer = Agent(
        role="Technical Report Writer",
        goal="Transform the evidence brief into a clear, well-structured, "
             "readable report in Markdown.",
        backstory=(
            "You are an experienced technical writer who turns dense research "
            "notes into reports that general readers can follow. You only use "
            "information found in the evidence brief and keep a logical flow."
        ),
        llm=llm,
        allow_delegation=False,
        verbose=True,
    )

    reviewer = Agent(
        role="Quality Assurance Reviewer",
        goal="Assess the report for clarity, completeness, evidence usage and "
             "unsupported claims, then return a refined final version.",
        backstory=(
            "You are a strict but constructive editor and fact-checker. You "
            "compare every claim in a report against the original evidence brief, "
            "remove or flag anything unsupported, and polish the language."
        ),
        llm=llm,
        allow_delegation=False,
        verbose=True,
    )

    # ---------------- Tasks ----------------
    research_task = Task(
        description=(
            f"Research the topic: '{topic}'.\n"
            "Produce an EVIDENCE BRIEF containing:\n"
            "1. A 2-3 sentence overview of the topic.\n"
            "2. 6-10 key findings, each as a bullet with a short supporting "
            "evidence note (data point, example, or well-known source).\n"
            "3. Key terms and definitions.\n"
            "4. Open questions, limitations or areas of uncertainty.\n"
            "Do NOT fabricate sources or statistics; if unsure, say so."
        ),
        expected_output=(
            "A structured evidence brief in Markdown with the sections: Overview, "
            "Key Findings (with evidence), Key Terms, Limitations/Uncertainties."
        ),
        agent=researcher,
    )

    writing_task = Task(
        description=(
            f"Using ONLY the evidence brief from the Researcher, write a structured "
            f"report on '{topic}'.\n"
            "Required structure: Title, Introduction, 3-5 body sections with "
            "headings, Conclusion. Reference the evidence from the brief and do "
            "not add new factual claims that are not in it."
        ),
        expected_output=(
            "A complete, well-organised draft report in Markdown (title, "
            "introduction, body sections, conclusion)."
        ),
        agent=writer,
        context=[research_task],                    # Researcher -> Writer
    )

    review_task = Task(
        description=(
            "Review the Writer's draft against the Researcher's evidence brief.\n"
            "Assess: (a) clarity, (b) completeness, (c) use of evidence, "
            "(d) unsupported or exaggerated claims.\n"
            "Then return the REFINED FINAL REPORT in Markdown, followed by a short "
            "'Reviewer Notes' section listing what you changed or removed and why."
        ),
        expected_output=(
            "The final, polished report in Markdown, followed by a brief "
            "'Reviewer Notes' section summarising the assessment and edits."
        ),
        agent=reviewer,
        context=[research_task, writing_task],      # Both earlier outputs -> Reviewer
    )

    return Crew(
        agents=[researcher, writer, reviewer],
        tasks=[research_task, writing_task, review_task],
        process=Process.sequential,
        verbose=True,
        memory=False,
    )


def run_crew(topic: str, model: str = DEFAULT_MODEL, base_url: str = DEFAULT_BASE_URL) -> dict:
    """Validate input, check Ollama, run the crew, return all stage outputs."""
    topic = validate_topic(topic)
    check_ollama(model, base_url)

    llm = build_llm(model, base_url)
    crew = build_crew(topic, llm)

    try:
        result = crew.kickoff()
    except Exception as exc:
        msg = str(exc).lower()
        if any(k in msg for k in ("connection", "connect", "refused", "timeout", "ollama")):
            raise ModelConnectionError(f"Lost connection to the Ollama model: {exc}") from exc
        raise

    tasks = crew.tasks
    return {
        "topic": topic,
        "research": tasks[0].output.raw if tasks[0].output else "",
        "draft": tasks[1].output.raw if tasks[1].output else "",
        "final": getattr(result, "raw", str(result)),
    }
