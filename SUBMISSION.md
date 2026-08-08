# Tuffy CLI: A Local-First AI Agent with a Self-Built Memory Brain

Hackathon: Push to Prod
Branch: `hackathon/tuffy-cli-submission`

## Theme

Building under **Build the *Next* Audacious**: **Next**, a genuinely new capability rather than an
incremental feature, and **Audacious**, a bold architectural bet backed by a real, working proof,
not a slide. Primary angle: **next frontier capability**. Elastimem is a self-built agent memory
framework, built as layers: temporally-versioned facts, hybrid recall, a background consolidation
worker, and a graph layer, all scaled by a hardware-aware Memory Governor across three tiers, not a
repackaging of vector-database-plus-chatbot memory. This event is a focused proof that the whole
layered framework works end to end through Claude, including its newest layer, the graph. Secondary
angle: **infrastructure everyone else will build on**. Elastimem is infrastructure other products
already build on, not code embedded only in this one.

## Devfolio submission fields

**Name**: Tuffy CLI: Memory-Native AI Agent

**Tagline**: A memory framework built for local AI agents

**Technologies**: python, claude, anthropic-api, sqlite, cli, llm-agent, agent-memory, elastimem,
llamacpp, voice-ai

---

## What is the problem your project solves?

Typical agent memory is a vector database bolted onto a chatbot: no sense of time, no sense of
relationships between facts, and no graceful behavior on weak hardware or no network. Tuffy CLI's
bet is that memory deserves its own architecture, and that "local-first" should be provable, not
just claimed. Elastimem is that architecture, built as layers: versioned facts, hybrid recall, a
background consolidation worker, and, its newest layer, a graph, all scaled by a Memory Governor
across three hardware tiers. This event proved that whole layered framework works end to end
through a real model, and proved local-first and Claude-is-core can both be true at once.

## How you are solving it?

**Elastimem is the key solution here**: a self-built memory framework for local AI agents, backed
entirely by one embedded SQLite database, not a separate vector database or hosted service, built
as four layers: versioned facts as plain SQLite rows (corrections version, never overwrite),
SQLite's own FTS5 full-text search plus semantic/vector recall, a background consolidation worker
off the reply path, and a knowledge graph via multi-hop SQL traversal against that same file. A
Memory Governor scales all four across three hardware tiers: **LITE** (no LLM/embedder call ever,
keyword-only recall, read-only 1-hop graph traversal), **STANDARD** (batched extraction, 1-hop
graph writes, dedupe consolidation), and **FULL** (per-turn extraction, 2-hop graph with
clustering, full LLM-assisted consolidation) — one architecture that degrades predictably rather
than three separate code paths.

Tuffy CLI is the terminal AI agent built around Elastimem: a ReAct-style tool-calling loop that
works identically across model providers, a tool registry plus skills and MCP support, and voice
mode, switchable between a local model and Claude live.

Built during this event:

- Brought Tuffy CLI current with Elastimem's full feature set including the graph layer, and
  verified the whole thing end to end rather than trusting that it imported, fixing two real gaps
  (a prompt template that never read the graph data, and a token budget that silently truncated
  graph extractions), and later pulled a further upstream fix that raises LITE tier's graph floor
  from no traversal to real 1-hop reads, re-verified directly against this machine's real LITE
  tier.
- Built a native Anthropic Messages API provider so Claude drives the agent loop and memory pipeline
  as a first-class model, verified live against the real API including a genuine bug only live
  testing caught.
- Built a complete, enforced online/offline network mode, live-switchable, that blocks API models
  and network tools offline rather than just labeling them off.
- Added Maya Research's cloud text-to-speech as the online voice engine alongside the existing
  local Whisper/Piper path offline, with the model's own reply style aware of which one is active.

Existing before this event (not built at this hackathon):

- Tuffy CLI's core: the tool-calling loop, local model loading, the OpenAI-compatible API provider,
  the tool registry, skills, and the MCP client.
- Voice mode's local path: Whisper STT and Piper TTS, offline.
- An earlier Elastimem integration (facts, episodic recall, lessons) without the graph layer,
  without online/offline mode, without the Claude provider, and without Maya TTS — all four new
  this event.
- Elastimem itself, including its graph layer: a separate standalone project that predates the
  event and already backs more than one product. New this event is bringing Tuffy CLI current with
  it and verifying it end to end, not writing Elastimem's own graph-layer code.

## How Did You Use Claude?

Claude is the model actually driving the agent: a native Anthropic Messages API provider built for
this event speaks Anthropic's real wire format directly, not an OpenAI-compatible shim, and Claude
Haiku 4.5 is the default model so both the tool-calling loop and Elastimem's background
memory-extraction pipeline run on Claude out of the box. Specifically, Claude is what "online" mode
means in Tuffy CLI: the enforced online/offline toggle puts Claude in the driver's seat whenever the
agent is online, reasoning, calling tools, and driving memory extraction itself, and only falls back
to a local model when offline. Verified live against the real API: streaming, a full tool-use loop
with self-correction, code execution rather than asserted answers, and Elastimem's memory pipeline
all confirmed working end to end with Claude generating the completions. Claude is also the
reasoning engine behind the graph-memory capability that is this submission's centerpiece,
extracting entities and relationships into Elastimem's knowledge graph and grounding replies in what
the graph surfaces back.

## What is the deployed URL for this project?

Tuffy CLI is a local-first terminal application with no web deployment by design. The public
repository is the closest equivalent: https://github.com/CodebyKumar/tuffy-cli

---

## Challenges we ran into

The real challenge was not packaging, it was that **typical agent memory design breaks down at
scale**: vector-similarity memory has no sense that a fact can be corrected over time, and no way to
answer relationship questions that live between facts rather than inside one. Elastimem's versioned
facts and graph layer exist specifically to close those two gaps.

- **A token budget too small once graph extraction was added** silently discarded whole extractions
  with no visible error, only caught by real end-to-end testing, not passing unit tests.
- **A prompt template that never read the graph data it was given** meant correctly stored graph
  data still never reached the model.
- **An invalid parameter combination on the Claude side** only surfaced once a real key hit the real
  API, not through any mock.
- Two smaller, ordinary fights: **unpushed local commits** on the Elastimem repository, and **a
  missing extras flag** that silently dropped voice dependencies during install.

## Key decisions

- Offline mode is enforced mechanically rather than just displayed, because a restriction the model
  can silently ignore proves nothing at demo time.
- Network mode is threaded through the existing agent loop and memory pipeline as a plain value
  rather than a duplicated code path, keeping local-versus-Claude and online-versus-offline as one
  system.
- The graph layer was prioritized for verification over adding new memory features, since it was
  Elastimem's newest and least-proven piece.
- Claude Haiku 4.5 was chosen as the default model to keep startup fast and cheap while still
  proving the full loop runs natively through Claude.

## Demo

The demo shows graph-memory recall working live through Claude, then the online-to-offline toggle
falling back to a local model and dropping network tools mid-session, then switching back with
both restored.

## Team

Solo build. Repository: this repository, branch `hackathon/tuffy-cli-submission`.
