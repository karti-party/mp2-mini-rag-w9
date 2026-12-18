# MP2 - Mini-RAG: Ask Your Documents

A small retrieval-augmented generation pipeline over five Sherlock Holmes
story summaries (`corpus/`). It loads the stories, splits them into
chunks, embeds them with `text-embedding-3-small`, stores them in Qdrant,
retrieves the top 3 chunks for a question and answers with `gpt-4o-mini`,
citing the story and section. Built with the `openai` and `qdrant-client`
libraries directly (no LangChain or LlamaIndex).

## Setup

```bash
pip install -r requirements.txt
```

Credentials come from the environment or a `.env` file (copy
`.env.example` to `.env`; `.env` is git-ignored):

- `OPENAI_API_KEY` is required.
- `QDRANT_URL` (and `QDRANT_API_KEY` for Qdrant Cloud) are optional. If
  `QDRANT_URL` is not set, the script uses a local on-disk Qdrant database in
  `qdrant_local/`, so no server is needed.

## Run

```bash
python mp2_rag.py ingest                              # build the collection (once)
python mp2_rag.py ask                                 # interactive questions
python mp2_rag.py validate | tee mp2_validation.txt   # predefined + learner questions
```

## Files

| File | What |
|---|---|
| `mp2_rag.py` | The pipeline |
| `corpus/` | The five story summaries (supplied with the course) |
| `data/predefined_questions.jsonl` | The two predefined validation questions |
| `data/learner_questions.jsonl` | My three questions |
| `mp2_validation.txt` | Output of `python mp2_rag.py validate` (final version) |
| `mp2_validation_baseline.txt` | Same command on the earlier baseline chunking (predefined questions only) |
| `mp2_experiments.md` | Reference table of the four chunking runs |
| `mp2_reflection.md` | Reflection |
