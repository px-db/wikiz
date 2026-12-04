# LLM Wiki Pattern (Andrej Karpathy)

Source: https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f

The LLM Wiki pattern proposes an alternative to stateless RAG and manual PKM vaults:

1. **Immutable Raw Layer (`raw/`)**: Users drop articles, notes, transcripts, and PDFs into `raw/`. These files are never edited by the wiki workflow.
2. **LLM-Maintained Wiki Layer (`wiki/`)**: Instead of re-chunking raw documents on every question, an LLM compiles new sources incrementally into interlinked Markdown pages (`[[wikilinks]]`), entity summaries, and syntheses.
3. **Key Artifacts**:
   - `index.md`: A live map of all wiki pages with concise descriptions so the agent can navigate quickly.
   - `log.md`: Append-only chronological record of every `ingest`, `query` synthesis, and `lint` run.
4. **Core Operations**:
   - `ingest`: Process new raw sources into updated/new wiki pages, index, and log.
   - `query`: Answer questions from the compiled wiki and optionally persist high-value syntheses back into `wiki/`.
   - `lint`: Audit consistency, contradictions, broken links, and orphan pages.
