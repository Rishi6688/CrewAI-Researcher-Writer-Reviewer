# CrewAI Researcher–Writer–Reviewer (Streamlit + Ollama)

Sequential multi-agent workflow:
**Researcher** (evidence brief) → **Writer** (structured report) → **Reviewer** (refined final report).

## Setup (VS Code terminal)

1. Install Ollama: https://ollama.com and pull a model:
   ```
   ollama pull llama3.2
   ```
   Make sure Ollama is running (`ollama serve` or the desktop app).

2. Create a virtual environment (Python 3.10–3.12 recommended):
   ```
   python -m venv venv
   venv\Scripts\activate        # Windows
   source venv/bin/activate     # macOS / Linux
   pip install -r requirements.txt
   ```

3. Run:
   ```
   streamlit run app.py
   ```

## Files
| File | Purpose |
|------|---------|
| `app.py` | Streamlit UI, Markdown display, download button, error messages |
| `crew_logic.py` | Agents, tasks, sequential crew, Ollama LLM, validation & error handling |
| `requirements.txt` | Dependencies |

## Requirement mapping
- Topic input → `st.text_input` (empty/short topics rejected → `MissingTopicError`)
- Three agents with role/goal/backstory → `crew_logic.build_crew`
- Dedicated tasks with `expected_output` → `research_task`, `writing_task`, `review_task`
- Sequential process → `Process.sequential`
- Context passing → Writer `context=[research]`, Reviewer `context=[research, writing]`
- Local Ollama via CrewAI → `LLM(model="ollama/<model>", base_url=...)`
- Markdown display + download → `st.markdown` + `st.download_button`
- Error handling → `check_ollama()` (server down / model not pulled) + try/except in UI

## Troubleshooting
- *Cannot connect to Ollama*: start Ollama; check the URL in the sidebar.
- *Model not available*: `ollama pull <model>`.
- Slow output: use a smaller model (e.g. `llama3.2:3b`).
