# AI Evolution

AI Evolution is a Copilot project canvas for exploring the current checkout without network access. Open the `ai-evolution` canvas to see a timeline of local Git tags and the latest 100 commits, then search, filter, refresh, or page through the results.

The timeline uses commit subjects and tag names as recorded in Git. It does not infer a feature list or fetch missing history. Shallow checkouts and missing tags can produce incomplete results. Tag dates use Git's `creatordate`, which can differ from release dates.

The `get_history` canvas action accepts optional `kind` (`all`, `commit`, or `tag`), `search`, and `page` fields and returns up to 50 matching events, counts, and shallow-checkout status. The extension requires Git on PATH and Node.js with JSON module import support. It does not persist canvas filters.

Run the focused checks from the repository root with `node --test .github\extensions\ai-evolution\history.test.mjs`.
