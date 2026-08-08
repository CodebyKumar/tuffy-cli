# Tuffy CLI: A Local-First AI Agent with a Self-Built Memory Brain

Hackathon: Push to Prod
Branch: `hackathon/tuffy-cli-submission`

## Theme

Building under **Build the *Next* Audacious**: **Next**, a genuinely new capability rather than an
incremental feature, and **Audacious**, a bold architectural bet backed by a real, working proof,
not a slide.

Primary angle: **next frontier capability**. Elastimem is a self-built agent memory framework, built
as layers: temporally-versioned facts, hybrid recall, a background consolidation worker, and a
graph layer for entity and relationship recall, all scaled by a hardware-aware Memory Governor
across three tiers, not a repackaging of vector-database-plus-chatbot memory. This event is a
focused proof that its newest layer, the graph, works end to end through Claude.

Secondary angle: **infrastructure everyone else will build on**. Elastimem is a standalone library
already backing more than one product, and Tuffy CLI plus Claude is the proof of integration.

## Devfolio submission fields

**Name**: Tuffy CLI: Memory-Native AI Agent

**Tagline**: A memory framework built for local AI agents

**Technologies**: python, claude, anthropic-api, sqlite, cli, llm-agent, agent-memory, elastimem,
llamacpp, voice-ai

---

## What is the problem your project solves?

Most "AI agents with memory" bolt a vector database onto a chatbot: embed every message, retrieve
the top-k nearest neighbors, and call it memory. That approach breaks down in a few concrete ways:

- **No sense of time.** A fact from three months ago looks identical to one from five minutes ago.
- **No sense of relationships.** It can retrieve individual facts by similarity, but can't answer a
  question that depends on how two facts connect to each other.
- **No graceful degradation.** Most setups assume the model, the embedder, and the network are
  always reachable, which breaks the moment you want a genuinely local-first assistant on
  constrained hardware.

Tuffy CLI's bet is that agent memory deserves its own architecture, not a wrapper around a vector
store, and that a local-first assistant should be able to prove it is actually local-first rather
than just claiming it. Elastimem is that architecture, built as layers: temporally-versioned facts,
hybrid recall, a background consolidation worker, and, its newest layer, a graph for entity and
relationship recall, all scaled to the available hardware by a Memory Governor across three tiers.
This event was about proving that whole layered framework actually works end to end through a real
model, not just its newest piece in isolation, and proving that the local-first claim and the
Claude-is-core claim can both be true in the same product at the same time.

## How you are solving it?

**Elastimem is the key solution here**: a self-built memory framework for local AI agents, backed
entirely by one embedded SQLite database, not a separate vector database, not a hosted service, no
external dependency to run offline. It's built as four layers:

- **Versioned facts.** Plain SQLite rows; a correction creates a new version, nothing is silently
  overwritten.
- **Hybrid recall.** SQLite's own FTS5 full-text search plus semantic/vector search over past
  conversation chunks, no external index or service.
- **A background consolidation worker.** Extracts and merges memory off the reply path, so it never
  blocks a turn.
- **A knowledge graph.** Entity and relationship recall via multi-hop `WITH RECURSIVE` SQL
  traversal against that same SQLite file, no graph library, its newest layer.

All four are scaled by a **Memory Governor** across three hardware tiers, not just "on" or "off":

- **LITE**: the hard floor — no LLM call and no embedder call, ever. Keyword-only recall, rule-based
  fact capture, and (as of this event's upstream update) real read-only 1-hop graph traversal
  against whatever graph already exists, though nothing new is written to it at this tier.
- **STANDARD**: embedder and LLM extraction on, batched every 2 turns; 1-hop graph expansion;
  dedupe-and-decay-level consolidation.
- **FULL**: per-turn background extraction; 2-hop graph expansion with clustering; full
  LLM-assisted consolidation, including merges.

The same code runs correctly whether the host has 2 GiB or 32 GiB free — it's one architecture that
degrades predictably, not three different code paths.

Tuffy CLI is the terminal AI agent built around Elastimem: a ReAct-style tool-calling loop that
works identically across model providers, a tool registry plus skills and MCP support, and voice
mode. It runs on a local model or on Claude, switching live, with the same tools and the same
Elastimem memory either way.

**What was built during this event's window**, not before it:

- **Brought Tuffy CLI current with Elastimem's complete feature set, including its graph layer, and
  verified the whole framework end to end inside a real agent**, not just that it imports.
  Verification found and fixed two real gaps: the system prompt was never reading the graph data
  Elastimem computed, and the background extraction worker's token budget was too small once graph
  extraction was added, silently truncating and discarding entire extractions. Both confirmed fixed
  with real stored data, not just passing tests, against Elastimem's own upstream suite and Tuffy
  CLI's full suite. Later in the same event, pulled a further upstream Elastimem fix that raises
  LITE tier's graph floor from no traversal at all to real 1-hop read traversal, re-verified
  directly against this machine's real LITE tier, the tier this development environment actually
  runs at.
- **Built a native Anthropic Messages API provider**, not a config entry pointing at an existing
  OpenAI-compatible path, so Claude drives the agent loop and the memory pipeline itself as a first-
  class model, not a bolted-on option. Verified live against the real API: streaming, a full
  tool-use loop with self-correction, and Elastimem's memory pipeline all running through Claude.
  Live testing caught and fixed a genuine bug (an invalid parameter combination) that no mock would
  have surfaced. Claude Haiku 4.5 is now the default model.
- **Built an enforced online/offline network mode**, live-switchable, that is mechanical rather than
  cosmetic: offline blocks API models from loading or being switched to, strips network-dependent
  tools from what the agent is even told it can call, and the agent's own self-description always
  reflects the real mode. This is what proves the local-first claim and the Claude-is-core claim can
  coexist in one system, not two features sitting next to each other.
- **Added Maya Research's cloud text-to-speech as the online voice engine**, alongside the existing
  local Whisper/Piper voice path offline, and made the model's own reply style aware of which one is
  active: a spoken-conversation instruction (plain sentences, no markdown or lists) is only injected
  into the system prompt when a reply will actually be read aloud by text-to-speech.

**Existing before this event (not built at this hackathon)**:

- **Tuffy CLI's core**: the ReAct-style tool-calling loop, local model loading via llama.cpp, the
  OpenAI-compatible API provider, the tool registry, the skills system, and the MCP client.
- **Voice mode's local path**: Whisper speech-to-text and Piper text-to-speech, offline.
- **An earlier Elastimem integration**: facts, episodic recall, and lessons wired into Tuffy CLI,
  but without the graph layer, without online/offline mode, without the Claude provider, and
  without Maya Research's cloud TTS — all four of those are new this event.
- **Elastimem itself**, as a framework, including its graph layer: a separate standalone project
  (`CodebyKumar/elastimem`) that predates this event entirely and already backs more than one
  product. What's new this event is bringing Tuffy CLI current with it and verifying it end to end,
  not writing Elastimem's own graph-layer code.

## How Did You Use Claude?

Claude is the model actually driving the agent, not a bolted-on option alongside it. A native
Anthropic Messages API provider was built for this event (`src/llm/anthropic_provider.py`) that
speaks Anthropic's real wire format directly: its own endpoint, `x-api-key`/`anthropic-version`
headers, a top-level `system` field, and its own streaming event shape, not an OpenAI-compatible
shim. Claude Haiku 4.5 is the default model, so both the ReAct tool-calling loop and Elastimem's
background memory-extraction pipeline run on Claude out of the box.

Specifically, **Claude is what "online" mode means in Tuffy CLI.** The enforced online/offline
toggle built for this event puts Claude in the driver's seat whenever the agent is online, reasoning,
calling tools, and driving memory extraction itself, and only falls back to a local model when
offline. Online isn't just "an API model is allowed"; it's Claude specifically driving the agent.

This was verified live against the real Anthropic API, not mocks:

- Streaming and non-streaming completions, and system-prompt translation, all confirmed correct.
- A full tool-use loop where Claude called real tools, self-corrected after malformed calls, and
  executed code rather than just asserting an answer.
- Elastimem's memory pipeline (remembering, recalling, building context) confirmed working end to
  end with Claude generating the completions.
- A genuine bug caught only by live testing: an invalid parameter combination the Messages API
  rejects outright, which no mocked test would have surfaced.

Claude is also the reasoning engine behind the graph-memory capability that is this submission's
centerpiece: it's the model whose completions extract entities and relationships into Elastimem's
knowledge graph, and whose replies are grounded in the "related topics" the graph surfaces back.

## What is the deployed URL for this project?

Tuffy CLI is a local-first terminal application by design, not a hosted web product, so there is no
live web deployment to link. The project's public repository is the closest equivalent, and where
judges can see the actual code, commit history, and test suite:

https://github.com/CodebyKumar/tuffy-cli

---

## What it is

Tuffy CLI is a terminal AI agent with:

- A ReAct-style agent loop that reasons, calls tools, and responds, using a simple prompt-based
  tool-call protocol rather than a specific provider's native function-calling format, so it works
  identically across model providers.
- A tool registry covering file editing, code execution, research (web search, translation), and
  more, plus a skills system and an MCP client so external MCP servers can register additional
  tools at runtime.
- Voice mode: Maya Research's cloud text-to-speech while online, local Whisper speech-to-text and
  Piper text-to-speech while offline, chosen automatically and switchable live with the same
  online/offline toggle that gates everything else.
- Persistent memory via Elastimem: versioned facts that are corrected rather than overwritten,
  hybrid keyword and semantic recall of past conversations, a background worker that extracts and
  consolidates memory without blocking replies, a Memory Governor that scales how much memory
  budget is used based on available hardware, and a graph layer that tracks entities and the
  relationships between them.
- A choice of model backend: local models running through llama.cpp, any OpenAI-compatible API,
  or Claude through Anthropic's native API, selectable per session and switchable live.
- An enforced online/offline mode: online allows API models and network tools, offline restricts
  the agent to a local model with no network-dependent tool even visible to it, and the choice is
  made at startup or changed live with a single command.

## Elastimem: the memory framework behind Tuffy CLI

Elastimem (`CodebyKumar/elastimem`) is our own standalone memory framework, and it is the core of
what makes Tuffy CLI's memory different from a typical vector-database-plus-chatbot setup. It
stores facts as a temporal record rather than overwriting them, recalls past conversations through
hybrid full-text and semantic search, runs a background worker that extracts and consolidates
memory without blocking replies, scales all of that to the available hardware through a Memory
Governor, and, its newest capability, builds a knowledge graph of entities and the relationships
between them from what the agent learns, retrievable through multi-hop traversal so a query about
one entity can surface connected ones. Elastimem already exists as a standalone library and already
backs more than one product, including Tuffy CLI.

During this event, the goal was to bring Tuffy CLI onto Elastimem's current state, including the
graph layer, and prove the whole framework actually works end to end inside a real agent, not just
that it imports. That work started with getting Elastimem's own repository current: the local copy
was eight commits ahead of what was published on GitHub, including the finished graph layer, so
that work was pushed publicly as a clean fast-forward before pinning Tuffy CLI to it.

Verification went past "it imports cleanly" and found two real gaps that would have made the graph
layer silently do nothing in production:

1. **The system prompt never read the graph data.** Elastimem's `build_context()` computes a
   `graph_context` section alongside the sections Tuffy CLI already used (facts, past moments,
   past sessions, lessons), but the prompt template only had lookups for the older four. Graph
   context was being computed and then dropped before it ever reached the model. Fixed by adding
   a "related topics" section to the prompt template, in Elastimem's own intended ordering.

2. **Background extraction was truncating before it could store any graph data.** Elastimem's
   default token budget for its background extraction worker is sized for extracting facts alone.
   With the graph layer active, Elastimem asks for facts, entities, and relationships in the same
   completion call once the hardware tier allows it, and the old budget was too small to let that
   larger response finish. The model's output was getting cut off mid-JSON, the parse was failing,
   and the entire extraction, facts included, was being silently discarded. Fixed by raising the
   token budget in both places Tuffy CLI opens an Elastimem store.

We confirmed both fixes with real data, not just passing tests: recorded a conversation turn
naming real entities, drained the background worker, and queried the database directly to confirm
graph nodes and edges were actually written. Then asked a follow-up question naming one of those
entities and confirmed the graph context appeared as a real section in the system prompt sent to
the model. We also ran Elastimem's own upstream graph test suite (47 of 47 passing) and Tuffy
CLI's full test suite (140 of 140 passing) throughout.

Later in the same event, a further upstream Elastimem commit landed that raises the graph floor on
low-RAM hardware: Elastimem's Memory Governor classifies a constrained environment at its lowest
tier, and that tier now caps how much of the graph can be rendered into the prompt at once rather
than turning graph retrieval off outright. On this machine (roughly 2 GiB of available RAM), that
tier is exactly where development happened, and graph traversal is confirmed working there directly
against the real stored data: a query naming a connected entity correctly surfaces it in the system
prompt when the result is small, and Elastimem's own governor keeps the render budget small enough
at this tier that a query pulling in many connected entities at once can still render empty, a
deliberate, documented resource tradeoff rather than a bug. Verified both cases directly against the
live database: a short result rendering correctly, and a larger one degrading to empty exactly as
designed.

## Online and offline mode

This is the piece that ties the local-first claim and the Claude-is-core claim together into one
system instead of two features that happen to sit next to each other.

Tuffy CLI now has a real, live-switchable network mode. Online allows API models, including
Claude, and allows network-dependent tools like web search and translation. Offline restricts the
agent to a local model running through llama.cpp and removes network-dependent tools entirely, not
just as a labeled restriction but as an enforced one:

- **Startup**: an arrow-key selector asks online or offline before any model loads, pre-selected on
  whatever was chosen last time. Offline never starts an API model, no matter what's saved as the
  general default, falling back to a local model instead.
- **Mid-session**: `/network online` / `/network offline` changes the mode live. Switching to
  offline while an API model is active automatically falls back to a local model rather than
  leaving an invalid one loaded, and switching models while offline refuses to select an API model
  in the first place.
- **Tool availability**: web search and translation are removed entirely from the list of tools the
  model is even told it has while offline, not just blocked when called, and are also refused at
  call time as a second layer of protection in case a stale prompt still mentions them.
- **Voice engine**: the same toggle picks Maya Research's cloud text-to-speech online versus local
  Piper text-to-speech offline, chosen automatically and re-resolved live if the mode changes
  mid-session.
- **Self-description**: every system prompt states the live network mode plainly, and a voice-mode
  reply is told explicitly to sound like natural spoken conversation rather than structured text, so
  the model never assumes a mode by default and answers questions about itself correctly either way.

Building this required no changes to the agent loop, the tool-call parser, or Elastimem itself.
Network mode is threaded through as a plain value read at prompt-build time and at startup
model-selection time, not a separate code path duplicated per mode. That matters for the pitch: the
same tool-calling and memory machinery verified against Claude above runs unmodified in offline
mode against a local model, which is the proof that this is one integration surface, not
Claude-specific plumbing bolted onto a separately-working local path.

## Challenges we ran into

The core challenge behind this whole event was not packaging. It was that the standard way people
build "memory" for an agent does not hold up once an agent runs for a long time and learns real
things about a real user.

- **Most memory frameworks treat every fact as equally true forever.** A typical
  vector-database-plus-chatbot setup embeds a message, stores it, and retrieves it by similarity.
  If the user later says something that contradicts an earlier fact, **there is no clean way to
  represent that**: the old embedding is still sitting there, still just as retrievable, with no
  sense that it has been superseded. Elastimem's fact store is **temporally versioned** instead: a
  correction creates a new version and the old one is kept as history, not silently overwritten or
  left to quietly compete with the truth. This event's job was proving that model survives contact
  with a real agent loop, not just a design document.
- **Similarity search alone cannot answer relationship questions.** "What do you know about Priya"
  is answerable by nearest-neighbor retrieval. "How is Priya connected to the Anthropic infra team"
  is not, because **that answer lives in the relationship between two facts**, not in either fact
  alone. This is the actual reason the graph layer exists: it is the difference between an agent
  that recalls sentences and one that recalls structure. Proving this worked meant proving the
  graph was actually being written to and actually being read back into what the model sees, not
  just that a `graph.py` module existed and imported cleanly.
- **That proof surfaced a real, silent failure mode.** Elastimem's background extraction worker
  asks the model for facts, entities, and relationships in one completion once the graph layer is
  active, and **the token budget carried over from fact-only extraction was too small** for that
  larger response. The completion was **getting cut off mid-JSON**, the parse was failing, and the
  entire extraction, facts included, was being thrown away with no error surfaced anywhere. This is
  exactly the kind of failure that "the import works, the tests pass" verification does not catch,
  because everything upstream of the silent discard looked fine. It only showed up once we recorded
  a real turn, drained the worker, and queried the database directly instead of trusting that
  `recall()` returning something meant it was returning the right thing.
- **A second, related gap was in how that data reached the model at all.** Even after the graph
  layer stored data correctly, **the prompt template had no code path reading the graph section**
  Elastimem was computing. The data existed, was correct, and was never shown to the model. Both
  gaps point at the same underlying risk: a memory framework that "works" at the storage layer can
  still fail completely at the point where it is supposed to change what the agent actually says,
  and the only way to catch that is to check the actual prompt the model receives, not the database
  in isolation.
- **The same pattern showed up again on the Claude integration, for a different reason.** The new
  Anthropic provider was **sending both `temperature` and `top_p` on every request**, inherited from
  sampling defaults tuned for a local model that allows both. Anthropic's API **rejects that
  combination outright**. No mock or unit test exercised the real API's validation rules, so this
  only surfaced once a real key hit the real endpoint. The lesson carried through the whole event:
  **verification that stops at "it imports" or "the mock returns 200" leaves exactly the failures
  that matter for a working demo unfound.**
- **The local Elastimem repository was eight commits ahead of GitHub.** The finished graph layer
  existed locally but had never been published, so that work had to be pushed before Tuffy CLI
  could be pinned to it.
- **Reinstalling dependencies silently dropped the voice packages.** Missing the voice extras flag
  during install dropped them without an obvious error, caught only by checking the install output
  rather than assuming it succeeded.

## Key decisions

- **Enforce offline mode mechanically, not cosmetically.** It would have been faster to make
  `/network` a display-only flag the model could see in its prompt and nothing more. We chose to
  make it refuse actions instead, blocking API model loads and switches while offline and removing
  network tools from the callable set, because a restriction the model can silently ignore proves
  nothing at demo time. An enforced one does.
- **Thread network mode as a value, not a parallel code path.** `/network` reuses the exact same
  agent loop, tool-call parsing, and Elastimem memory pipeline already verified against Claude.
  Mode is just an input to prompt-building and startup model selection. That keeps the
  Claude-versus-local and online-versus-offline stories as one coherent system rather than two
  integrations that happen to coexist.
- **Prioritize verifying the graph layer over adding new memory capabilities.** Elastimem already
  had solid fact and episodic recall; the graph layer was its newest, least-proven piece and the
  one closest to "next frontier capability" rather than a repackaging of existing retrieval. Given
  a fixed window, proving that piece worked end to end mattered more than adding a fifth memory
  feature.
- **Claude Haiku 4.5 as the default model**, not Opus or Sonnet, to keep the default startup
  experience fast and inexpensive while still proving the full agent loop and memory pipeline run
  natively through Claude. Users can switch to a larger Claude model at any time.

## Demo

The demo shows two things live, end to end. First, graph-memory recall working through Claude: a
real entity mentioned in conversation is picked up by the background memory worker, and a later
question naming that entity surfaces the connection in a related-topics section of what the model
actually sees and answers from, not just a claim that memory exists. Second, the online and
offline toggle: the session starts on Claude, switches to offline mid-conversation, and the agent
falls back to a local model with web search and translation removed from what it can even call,
then switches back online with both restored, proving the restriction is real and not cosmetic.

## Team

Solo build. Repository: this repository, branch `hackathon/tuffy-cli-submission`.
