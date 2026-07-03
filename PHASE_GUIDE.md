# Two-Phase Build Guide (VS Code)

Phase 1 gets the core RAG engine running in the terminal (do this today).
Phase 2 adds the web UI on top (do this whenever — 15 minutes).

---

## PHASE 1 — Core engine, terminal Q&A (today)

Files used: `rag_engine.py`, `requirements.txt`, `.env`

### Step 1. Install the tools (one time)
1. Install **Python 3.11 or 3.12** from python.org — during install check ✅ "Add Python to PATH"
2. Install **VS Code** from code.visualstudio.com
3. Open VS Code → Extensions icon on the left (or Ctrl+Shift+X) → install **Python** (by Microsoft)

### Step 2. Open the project
1. Unzip `rag-doc-qa.zip` to somewhere like `C:\Projects\rag-doc-qa`
2. In VS Code: **File → Open Folder** → select the `rag-doc-qa` folder

### Step 3. Open the terminal inside VS Code
Press **Ctrl + `** (the backtick key, above Tab). A terminal panel opens at the bottom, already in your project folder.

### Step 4. Create and activate the virtual environment
```
python -m venv venv
venv\Scripts\activate
```
You should now see `(venv)` at the start of the terminal line.

If Windows blocks activation with a "running scripts is disabled" error, run this once, then retry:
```
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

Also tell VS Code to use this environment: press **Ctrl+Shift+P** → type "Python: Select Interpreter" → pick the one that shows `('venv')`.

### Step 5. Install Phase 1 dependencies only
```
pip install langchain==0.3.25 langchain-community==0.3.24 langchain-openai==0.3.16 langchain-text-splitters==0.3.8 faiss-cpu==1.11.0 pypdf==5.5.0 python-dotenv==1.1.0
```

### Step 6. Add your OpenAI key
1. In the VS Code file explorer (left panel), right-click → **New File** → name it exactly `.env`
2. Put one line in it:
```
OPENAI_API_KEY=sk-your-real-key-here
```
(Get a key at platform.openai.com/api-keys — add ~$5 credit.)

### Step 7. Run it
Drop any PDF into the project folder (e.g. `test.pdf`), then:
```
python rag_engine.py test.pdf
```
You'll see `Indexed N chunks...`, then a `Q:` prompt. Ask questions about the PDF — each answer shows the response time and which file/page it came from. **Ctrl+C** to quit.

✅ **Phase 1 done** — you have a working RAG pipeline: chunking, FAISS vector store, retrieval, and cited answers.

---

## PHASE 2 — Web UI with upload + chat (later)

Files used: `app.py` (already in the folder)

### Step 1. Reopen the project
VS Code → open the folder → **Ctrl + `** for the terminal → activate the venv again:
```
venv\Scripts\activate
```

### Step 2. Install Streamlit
```
pip install streamlit==1.45.0
```

### Step 3. Launch the app
```
streamlit run app.py
```
Your browser opens at `http://localhost:8501`.

### Step 4. Use it
1. Sidebar → upload one or more PDFs
2. Click **Build index**
3. Ask questions in the chat box — answers show latency and expandable source citations

To stop the app: click in the terminal and press **Ctrl+C**.

✅ **Phase 2 done** — full app: upload → index → chat → cited answers.

---

## After both phases: push to GitHub
```
git init
git add .
git commit -m "RAG document Q&A system - LangChain + FAISS + OpenAI"
```
Then create an empty repo on github.com and follow its "push an existing repository" commands. Your `.gitignore` already keeps the `.env` key and index out of the repo.
