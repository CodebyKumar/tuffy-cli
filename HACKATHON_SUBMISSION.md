# Tuffy CLI: A Local-First AI Agent with a Self-Built Memory Brain

Hackathon: Push to Prod
Branch: `hackathon/tuffy-cli-submission`

## Theme

Building under **Build the *Next* Audacious**: **Next**, a genuinely new capability rather than an
incremental feature, and **Audacious**, a bold architectural bet backed by a real, working proof,
not a slide.

Primary angle: **next frontier capability**. Elastimem is a self-built agent memory framework,
temporally-versioned facts, hybrid recall, a background consolidation worker, a hardware-aware
Memory Governor, and a graph layer for entity and relationship recall, not a repackaging of
vector-database-plus-chatbot memory. This event is a focused proof that its newest capability, the
graph layer, works end to end through Claude.

Secondary angle: **infrastructure everyone else will build on**. Elastimem is a standalone library
already backing more than one product, and Tuffy CLI plus Claude is the proof of integration.

## Project name and description

**Name**: Tuffy CLI

**One-liner**: A terminal AI agent that remembers like a person, not a chatbot, and can run
entirely offline or with Claude driving it, on the same codebase, with the same tools.

**Description**: Tuffy CLI is a local-first terminal AI agent built around Elastimem, a
self-built memory framework that stores temporally-versioned facts, recalls past conversations
with hybrid full-text and semantic search, builds a knowledge graph of entities and relationships
from what it learns, and scales all of that to the hardware it's running on. During this event we
brought Tuffy CLI current with Elastimem's complete feature set, including its graph layer, and
verified the whole framework end to end inside a real agent. We also wired Claude in as a native
model provider so it drives the agent loop and the memory pipeline itself, and built an enforced
online/offline mode so the same agent can run on Claude in the cloud or entirely on a local model
with zero network access, switching live, with tool availability and the agent's own
self-description changing to match.

## The problem

Most "AI agents with memory" bolt a vector database onto a chatbot: embed every message, retrieve
the top-k nearest neighbors, and call it memory. That approach has no sense of time (a fact from
three months ago looks the same as one from five minutes ago), no sense of relationships between
things it has learned, and no way to scale itself down gracefully on constrained hardware. It also
tends to assume the model is always reachable over the network, which breaks the moment you want a
genuinely local-first assistant.

Tuffy CLI's bet is that agent memory deserves its own architecture, not a wrapper around a vector
store, and that a local-first assistant should be able to prove it is actually local-first rather
than just claiming it. Elastimem is that architecture. This event was about proving Elastimem's
newest capability, the graph layer, works end to end through a real model, and proving that the
local-first claim and the Claude-is-core claim can both be true in the same product at the same
time.

## What it is

Tuffy CLI is a terminal AI agent with:

- A ReAct-style agent loop that reasons, calls tools, and responds, using a simple prompt-based
  tool-call protocol rather than a specific provider's native function-calling format, so it works
  identically across model providers.
- A tool registry covering file editing, code execution, research (web search, translation), and
  more, plus a skills system and an MCP client so external MCP servers can register additional
  tools at runtime.
- Voice mode, using local Whisper for speech-to-text and Piper for text-to-speech.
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

## What we built during this event

Everything below was built or verified during the hackathon's working window. See the disclosure
section at the end of this document for exactly what predates the event.

### Elastimem: the memory framework behind Tuffy CLI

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

On low-RAM hardware, Elastimem's Memory Governor classifies the environment at its lowest tier,
which caps how much of the graph can be rendered into the prompt at once rather than turning graph
retrieval off outright. On this machine (roughly 2 GiB of available RAM), that tier is exactly
where development happened, and graph traversal is confirmed working there directly against the
real stored data: a query naming a connected entity correctly surfaces it in the system prompt when
the result is small, and Elastimem's own governor keeps the render budget small enough at this tier
that a query pulling in many connected entities at once can still render empty, a deliberate,
documented resource tradeoff rather than a bug. Verified both cases directly against the live
database: a short result rendering correctly, and a larger one degrading to empty exactly as
designed.

### Claude API integration

We built a native Anthropic Messages API provider (`src/llm/anthropic_provider.py`), not a config
entry pointing at an existing OpenAI-compatible code path. Anthropic's wire format is genuinely
different: a separate endpoint, `x-api-key` and `anthropic-version` headers, a top-level `system`
field instead of a system role message, and a different streaming event shape. All of that is
translated in the new adapter, registered as provider `anthropic` alongside the existing local and
OpenAI-compatible providers. Three real Claude model cards were added (Opus 5, Sonnet 5, Haiku
4.5), and the `/models` command now groups its listing by provider so Claude sits clearly
alongside local and other API models.

A useful architectural finding here: Tuffy CLI's agent loop parses tool calls out of plain streamed
text using a simple tagged format, rather than relying on any provider's native structured
tool-calling JSON. That meant the Claude adapter only needed to translate chat and streaming
format, not reimplement tool-calling from scratch, and the existing tool-use prompting worked
through Claude with no changes.

We verified this live against the real Anthropic API with a real key, not with mocks: non-streaming
and streaming completions, and system-prompt translation, all confirmed correct; a full tool-use
loop where Claude called file-save and code-execution tools, self-corrected after two malformed
calls, and then actually executed Python to compute an arithmetic answer rather than asserting it;
and Elastimem's memory pipeline, remembering, recalling, and building context, all confirmed
working end to end with Claude generating the underlying completions.

Live testing also caught a real bug that no mock would have found: the adapter was sending both
`temperature` and `top_p` on every request, inherited from a sampling-defaults setup tuned for
local models, which allows both. Anthropic's Messages API rejects that combination outright with a
400 error. Fixed by making the two parameters mutually exclusive, with `temperature` taking
priority. The full test suite still passed after the fix.

Claude Haiku 4.5 is now Tuffy CLI's default model, so out of the box the agent loop and the memory
extraction pipeline are both driven by Claude.

### Online and offline mode

This is the piece that ties the local-first claim and the Claude-is-core claim together into one
system instead of two features that happen to sit next to each other.

Tuffy CLI now has a real, live-switchable network mode. Online allows API models, including
Claude, and allows network-dependent tools like web search and translation. Offline restricts the
agent to a local model running through llama.cpp and removes network-dependent tools entirely, not
just as a labeled restriction but as an enforced one.

At every startup, before any model loads, an arrow-key selector asks whether to run online or
offline, pre-selected on whatever was chosen last time. If offline is chosen, the agent will not
start an API model no matter what is saved as the general default, falling back to a local model
instead. The choice can also be changed mid-session with a `/network online` or `/network offline`
command: switching to offline while an API model is active automatically falls back to a local
model rather than leaving an invalid one loaded, and switching models while offline refuses to
select an API model in the first place.

Tool availability changes with the mode. Web search and translation are network-dependent tools,
and while offline they are removed entirely from the list of tools the model is even told it has,
not just blocked when called. They are also refused at call time as a second layer of protection,
in case a stale prompt still mentions them.

The agent's own self-description changes with the mode too. Every system prompt now states the
live network mode plainly, so the model never assumes it is local or online by default and answers
questions about itself correctly regardless of which mode it is actually running in.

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
  If the user later says something that contradicts an earlier fact, there is no clean way to
  represent that: the old embedding is still sitting there, still just as retrievable, with no
  sense that it has been superseded. Elastimem's fact store is temporally versioned instead: a
  correction creates a new version and the old one is kept as history, not silently overwritten or
  left to quietly compete with the truth. This event's job was proving that model survives contact
  with a real agent loop, not just a design document.
- **Similarity search alone cannot answer relationship questions.** "What do you know about Priya"
  is answerable by nearest-neighbor retrieval. "How is Priya connected to the Anthropic infra team"
  is not, because that answer lives in the relationship between two facts, not in either fact
  alone. This is the actual reason the graph layer exists: it is the difference between an agent
  that recalls sentences and one that recalls structure. Proving this worked meant proving the
  graph was actually being written to and actually being read back into what the model sees, not
  just that a `graph.py` module existed and imported cleanly.
- **That proof surfaced a real, silent failure mode.** Elastimem's background extraction worker
  asks the model for facts, entities, and relationships in one completion once the graph layer is
  active, and the token budget carried over from fact-only extraction was too small for that
  larger response. The completion was getting cut off mid-JSON, the parse was failing, and the
  entire extraction, facts included, was being thrown away with no error surfaced anywhere. This is
  exactly the kind of failure that "the import works, the tests pass" verification does not catch,
  because everything upstream of the silent discard looked fine. It only showed up once we recorded
  a real turn, drained the worker, and queried the database directly instead of trusting that
  `recall()` returning something meant it was returning the right thing.
- **A second, related gap was in how that data reached the model at all.** Even after the graph
  layer stored data correctly, the prompt template that assembles the system prompt had no code
  path reading the graph section Elastimem was computing. The data existed, was correct, and was
  never shown to the model. Both gaps point at the same underlying risk: a memory framework that
  "works" at the storage layer can still fail completely at the point where it is supposed to
  change what the agent actually says, and the only way to catch that is to check the actual prompt
  the model receives, not the database in isolation.
- **The same pattern showed up again on the Claude integration, for a different reason.** The new
  Anthropic provider was sending both `temperature` and `top_p` on every request, inherited from
  sampling defaults tuned for a local model that allows both. Anthropic's API rejects that
  combination outright. No mock or unit test exercised the real API's validation rules, so this
  only surfaced once a real key hit the real endpoint. The lesson carried through the whole event:
  verification that stops at "it imports" or "the mock returns 200" leaves exactly the failures
  that matter for a working demo unfound.
- Two smaller, more ordinary fights along the way: the local Elastimem repository with the
  finished graph layer was eight commits ahead of what was published on GitHub, so that work had to
  be pushed publicly before Tuffy CLI could be pinned to it; and reinstalling dependencies without
  the voice extras flag silently dropped the voice-related packages, caught only by checking the
  install output rather than assuming it succeeded.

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

## Pre-existing work disclosure

**Existing before the event (August 8, 2026)**: Tuffy CLI itself, including local and API model
switching through an OpenAI-compatible provider, the tool registry, the skills system and MCP
client, voice mode, and an earlier Elastimem integration covering facts, episodic recall, and
lessons, without the graph layer wired in. Elastimem itself, including its graph layer, is a
separate standalone project that also predates this event.

**Built during the event**: publishing Elastimem's local graph-layer work to GitHub and bringing
Tuffy CLI current with it, verified with upstream tests, direct database verification, and the
full Tuffy CLI test suite; a new native Anthropic Messages API provider with
three registered Claude model cards, not a configuration entry reusing an existing path, verified
live against the real API including a full tool-use loop and a real bug fix found only through live
testing; grouping the `/models` listing by provider; and a complete, enforced online/offline
network mode built end to end, including the startup selector, the `/network` command, persisted
mode across sessions, enforced restrictions on model loading and switching, tool-list filtering,
call-time refusal of network tools, and live network-mode awareness in the agent's own
self-description.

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
