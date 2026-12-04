# Open Knowledge Format (OKF) — Ringkasan Spesifikasi

Source: https://github.com/open-knowledge-format/open-knowledge-format

Open Knowledge Format (OKF) is a lightweight, plain-text specification for structuring human- and agent-readable knowledge bases using standard Markdown files with YAML frontmatter.

Key characteristics of OKF:
- Each concept file begins with YAML frontmatter describing its type, title, tags, provenance (`sources`), generation/verification metadata, and lifecycle `status`.
- Knowledge bases are organized as directory bundles with two reserved structural files: `index.md` for progressive disclosure and topic routing, and `log.md` for chronological change tracking.
- Provenance and trust are first-class citizens: sources carry credibility signals, and lifecycle states (`active`, `draft`, `verified`, `disputed`, `deprecated`) help AI agents reason about freshness and reliability.
- Designed to be Git-friendly, diffable, and free from proprietary database lock-in.
