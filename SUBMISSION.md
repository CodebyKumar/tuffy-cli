# Tuffy CLI: A Local-First AI Agent with a Self-Built Memory Brain

Hackathon: Push to Prod
Branch: `hackathon/tuffy-cli-submission`

## Theme

Building under **Build the *Next* Audacious**: **Next**, a genuinely new capability rather than an
incremental feature, and **Audacious**, a bold architectural bet backed by a real, working proof,
not a slide. Primary angle: **next frontier capability**. Elastimem is a self-built agent memory
framework, not a repackaging of vector-database-plus-chatbot memory, and this event is a focused
proof that its newest capability, the graph layer, works live through Claude. Secondary angle:
**infrastructure everyone else will build on**. Elastimem is infrastructure other products already
build on, not code embedded only in this one.

## Project name and description

**Name**: Tuffy CLI

**One-liner**: A terminal AI agent that remembers like a person, not a chatbot, and can run
entirely offline or with Claude driving it, on the same codebase, with the same tools.

**Description**: A local-first terminal AI agent built around Elastimem, our own memory framework
with versioned facts, hybrid recall, and a knowledge graph. This event brought Tuffy CLI current
with Elastimem's full feature set and proved it end to end, wired Claude in as a native model
provider driving the agent loop and memory pipeline, and built an enforced online/offline mode
that switches live.

## The problem

Typical agent memory is a vector database bolted onto a chatbot: no sense of time, no sense of
relationships between facts, and no graceful behavior on weak hardware or no network. Tuffy CLI's
bet is that memory deserves its own architecture, and that "local-first" should be provable, not
just claimed. Elastimem is that architecture; this event proved its newest capability, the graph
layer, works through a real model, and proved local-first and Claude-is-core can both be true at
once.

## What it is

A terminal AI agent with a ReAct-style tool-calling loop that works identically across model
providers, a tool registry plus skills and MCP support, voice mode, Elastimem-backed persistent
memory (versioned facts, hybrid recall, background consolidation, hardware-aware budgets, and a
relationship graph), a choice of local, OpenAI-compatible, or Claude model backends, and an
enforced online/offline mode switchable at startup or live.

## What we built during this event

### Elastimem: the memory framework behind Tuffy CLI
Elastimem already existed as a standalone memory framework backing more than one product. This
event brought Tuffy CLI current with its full feature set, including the graph layer, and verified
the whole thing end to end rather than trusting that it imported. That verification found and fixed
two real gaps: the system prompt was never reading the graph data Elastimem computed, and the
background extraction worker's token budget was too small once graph extraction was added, silently
truncating and discarding entire extractions. Both were confirmed fixed with real stored data, not
just passing tests, and Elastimem's upstream suite (47/47) plus Tuffy CLI's full suite (140/140)
passed throughout. One caveat: graph retrieval needs a hardware tier above Elastimem's lowest tier
to be active, worth confirming on the demo machine ahead of time.

### Claude API integration
Built a real Anthropic Messages API provider, not a config entry on an existing OpenAI-compatible
path. Verified live against the real API: streaming, a full tool-use loop with self-correction, and
Elastimem's memory pipeline all running through Claude. Live testing caught and fixed a genuine bug,
an invalid parameter combination the mocked path never would have surfaced. Claude Haiku 4.5 is now
the default model.

### Online and offline mode
A live-switchable network mode, chosen at startup or with `/network online|offline`, that is
enforced rather than cosmetic: offline blocks API models from loading or being switched to, strips
network-dependent tools from what the agent is even told it can call, and the agent's own
self-description always reflects the real mode. This is the piece that proves Claude-is-core and
local-first can coexist in one system, not two features sitting next to each other.

## Challenges we ran into

The real challenge was not packaging, it was that typical agent memory design breaks down at scale.
Vector-similarity memory has no sense that a fact can be corrected over time, and no way to answer
relationship questions that live between facts rather than inside one. Elastimem's versioned facts
and graph layer exist specifically to close those two gaps, and proving that meant catching two
silent failures that only real end-to-end testing would surface: a token budget too small once graph
extraction was added, which discarded whole extractions with no visible error, and a prompt template
that never read the graph data it was given. The same pattern repeated on the Claude side, where an
invalid parameter combination only surfaced once a real key hit the real API. Two smaller,
ordinary fights also came up: unpushed local commits on the Elastimem repository, and a missing
extras flag that silently dropped voice dependencies during install.

## Key decisions

Offline mode is enforced mechanically rather than just displayed, because a restriction the model
can silently ignore proves nothing at demo time. Network mode is threaded through the existing agent
loop and memory pipeline as a plain value rather than a duplicated code path, keeping local-versus-
Claude and online-versus-offline as one system. The graph layer was prioritized for verification over
adding new memory features, since it was Elastimem's newest and least-proven piece. Claude Haiku 4.5
was chosen as the default model to keep startup fast and cheap while still proving the full loop runs
natively through Claude.

## Pre-existing work disclosure

Existing before the event: Tuffy CLI itself (local/API model switching, tool registry, skills and
MCP client, voice mode, an earlier Elastimem integration without the graph layer). Elastimem itself,
including its graph layer, is a separate standalone project that also predates the event.

Built during the event: publishing and adopting Elastimem's current state including the graph layer,
verified end to end; a new native Anthropic Messages API provider with three Claude model cards,
verified live; and a complete, enforced online/offline network mode built from the startup selector
through tool-list filtering and live self-description.

## Demo plan

Show graph-memory recall working live through Claude, then switch from online to offline mid-session
and show the fallback to a local model along with network tools disappearing, then switch back.

## Team and submission details

Solo build. GitHub repository: this repository, branch `hackathon/tuffy-cli-submission`. Devfolio
submission to be completed once event registration and tracks are confirmed on the platform.
