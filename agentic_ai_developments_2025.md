# Agentic AI: What's Proven, What's New, and What's Research-Backed (2025–2026)
> Stack context: LangChain / LangGraph. Focus: production-grade improvements.

---

## PART 1 — WHAT YOU ALREADY KNOW (With Real Use Cases)

These are the techniques you listed. Described here with their actual agentic use cases so the picture is complete.

---

### 1. Prompt & Context Engineering

**What it is:** Carefully structuring the system prompt, user message, and injected context to steer agent behavior predictably.

**Use cases in an agentic setting:**

- **Role + goal + constraint framing**: Instead of `"You are a helpful assistant"`, use `"You are a backend automation agent. Your goal is to classify the user's intent into one of [tool_A, tool_B, tool_C]. You must always return valid JSON. Never make up data."` This dramatically narrows the action space and reduces hallucination.
- **Chain-of-thought forcing**: Adding `"Think step by step before deciding which tool to call"` to the system prompt measurably improves tool selection accuracy on multi-hop tasks.
- **Negative examples**: Providing examples of what the agent should NOT do (wrong tool calls, wrong output format) reduces failure modes more than positive examples alone.
- **Persona-driven reflection**: In Reflexion-style loops (see Part 2), the same LLM acts as both generator and critic by switching personas via prompt — e.g., `"Now critique the above output as a strict QA engineer"`.
- **In-context few-shot tool use**: Showing 2–3 examples of `(query → tool_call → result → reasoning)` sequences in the system prompt dramatically improves agentic reliability on domain-specific tasks.

**LangGraph angle:** Your `StateGraph` node functions receive the full `State`. Prompt engineering is how you inject the right slice of state (e.g., `state["errors"]`, `state["plan"]`) into each LLM call without ballooning the context.

---

### 2. RAG (Retrieval-Augmented Generation)

**What it is:** Retrieving relevant documents/chunks from a vector store at runtime and injecting them into the LLM prompt as grounding context.

**Use cases in an agentic setting:**

- **Tool-augmented RAG**: The agent has a `retrieve_docs` tool it can call on demand (Agentic RAG — see Part 2). Rather than always retrieving upfront, the agent decides *when* it needs external knowledge, reducing irrelevant context injection.
- **Per-node RAG in LangGraph**: Different nodes retrieve from different sources. A "policy lookup" node retrieves from a compliance vector store; a "product info" node retrieves from a product catalog. Each stays scoped.
- **RAG as a guardrail**: Retrieved chunks can be used to verify the agent's output — the model generates an answer, then a second call checks it against retrieved ground truth (CRITIC pattern).
- **Hybrid retrieval**: Combining dense (embedding) search with sparse (BM25/keyword) search improves recall on structured data like product codes, names, and IDs where pure semantic search underperforms.

**Key limitation:** Standard RAG treats every query independently. It doesn't model relationships between entities. This is what GraphRAG (Part 2) addresses.

---

### 3. Markdown Files (`.md` as Agent Knowledge/Instructions)

**What it is:** Storing agent instructions, tool descriptions, personas, workflow rules, and domain knowledge as `.md` files loaded at runtime.

**Use cases in an agentic setting:**

- **Dynamic system prompt assembly**: Load `agent_persona.md` + `tool_instructions.md` + `domain_rules.md` at startup. Swap out `domain_rules.md` per client/tenant without touching code.
- **Procedural memory**: A `lessons_learned.md` that the agent appends to after task completion. Next session, it's loaded into the system prompt as "agent memory" (primitive but effective).
- **Tool documentation as context**: Each tool's `.md` describes input/output schema, failure modes, and usage examples. Injected into the prompt before tool selection reduces incorrect invocations.
- **Changelog injection**: For code agents, loading `CHANGELOG.md` or `ARCHITECTURE.md` gives the LLM real structural context rather than relying on hallucinated assumptions about the codebase.

**Practical tip:** Use Jinja2 templating inside `.md` files. At load time, substitute `{{ user_name }}`, `{{ current_date }}`, `{{ last_error }}` — this turns static docs into dynamic context without embedding logic in prompts.

---

### 4. Folder Structure for Routing

**What it is:** Organizing agent logic, tools, and prompts into a filesystem hierarchy that mirrors the agent's decision tree or domain specialization, used as a routing mechanism.

**Use cases in an agentic setting:**

- **Multi-domain agent routing**: `agents/billing/`, `agents/support/`, `agents/engineering/` — each subfolder contains the sub-agent's system prompt, tools, and schema. An orchestrator reads the folder structure to discover available specialists.
- **Prompt versioning**: `prompts/v1/`, `prompts/v2/` — allows A/B testing or safe rollback without code changes.
- **Tool registry pattern**: `tools/external/`, `tools/internal/`, `tools/mocked/` — the agent loads tools from the appropriate folder based on environment (dev vs prod). Mocked tools are used in CI/CD eval runs.
- **LangGraph graph-as-folders**: Each LangGraph node maps to a folder containing its prompt template, output schema (Pydantic), and unit tests. Makes the graph human-navigable for teams.

---

## PART 2 — NEW / PROVEN TECHNIQUES (Things You Likely Don't Have)

---

### 5. Reflexion & Self-Reflection Loops

**What it is:** An inference-time self-correction pattern where the same (or a second) LLM critiques the agent's output, stores the critique as episodic memory, and retries. Introduced by Shinn et al. (Northeastern, 2023) — no retraining, no gradient updates.

**Why it works:** LLMs are good at *talking about* mistakes even when they make them. Externalizing the critique into natural language leverages the model's strongest skill.

**The loop:**

```
Generate(task) → Evaluate(output) → Reflect(critique) → Store(critique in memory) → Retry(task + critique)
```

**LangGraph implementation:**

```python
# Simplified structure
graph.add_node("generator", run_generation)
graph.add_node("evaluator", run_evaluation)
graph.add_node("reflector", run_reflection)

graph.add_conditional_edges(
    "evaluator",
    route_on_quality,   # passes if good enough, loops back if not
    {"good": END, "retry": "reflector"}
)
graph.add_edge("reflector", "generator")
```

**Real use case:** Code generation agent. First pass produces buggy code. Evaluator runs the code and captures the error. Reflector generates: `"The error was a KeyError because I assumed the dict always has key X. Next attempt: add a .get() with a default."` This critique is prepended to the next generation prompt. Pass rate on coding benchmarks improves significantly.

**Variants:**
- **Basic Reflection**: Generator + Reflector as a fixed loop (N iterations). Simple, fast.
- **Reflexion (full)**: Generator + Evaluator + Reflector + persistent episodic memory. Critique persists across sessions.
- **Self-Refine** (Madaan et al., 2023): Three separate prompts for generate → feedback → refine, effective across reasoning and coding.
- **CRITIC** (Gou et al., 2024): Uses tool outputs (e.g., web search, code execution) to ground the critique rather than relying on the LLM's self-assessment alone.

**Research paper:** *"Reflexion: Language Agents with Verbal Reinforcement Learning"* — Shinn et al., 2023 (arXiv:2303.11366)

---

### 6. Structured Memory Architecture (The 4-Type Model)

**What it is:** Moving beyond a single vector store to a layered memory system modeled after cognitive science. Each memory type serves a different agentic function.

**The four types and their agent-level roles:**

| Memory Type | What It Stores | Implementation |
|---|---|---|
| **Working Memory** | Current context window: system prompt, conversation, retrieved chunks, tool outputs | The active `State` in LangGraph |
| **Episodic Memory** | Past experiences: task trajectories, what happened in what sequence | Vector store + timestamp + salience score |
| **Semantic Memory** | Generalised facts and domain knowledge | Vector store or knowledge graph |
| **Procedural Memory** | How the agent should behave: routing rules, tool call patterns, skills | System prompt, `.md` files, fine-tuned weights |

**Critical insight:** All memory types must be *retrieved into the context window* to influence generation. The LLM only reasons over what's in its current context. Everything else is just storage.

**Episodic memory retrieval — the 3-factor scoring** (from *Generative Agents*, Park et al. 2023):

```
score = α·recency + β·relevance + γ·salience
```

- **Recency**: Exponential decay from last access time.
- **Relevance**: Cosine similarity between query embedding and memory embedding.
- **Salience**: Importance score assigned at storage time ("how surprising or significant was this?").

**LangGraph + Mem0 pattern:**

```python
from mem0 import Memory

m = Memory()

# After task completion, store experience
m.add(
    f"Task: {task}. Outcome: {outcome}. Key lesson: {lesson}",
    user_id="agent_session_001"
)

# At task start, retrieve relevant memories
memories = m.search(current_task_description, user_id="agent_session_001")
```

**Research papers:**
- *"Memory in the Age of AI Agents"* — arXiv:2512.13564 (Dec 2025)
- *"Episodic Memory is the Missing Piece for Long-Term LLM Agents"* — arXiv:2502.06975 (2025)
- *"A-MEM: Agentic Memory for LLM Agents"* — arXiv:2502.12110 (2025)
- **CoALA** (*Cognitive Architectures for Language Agents*, Princeton/CMU) — the canonical taxonomy paper all frameworks reference.

**Production tool: [Mem0](https://github.com/mem0ai/mem0)** — open source, production-ready long-term memory layer for agents. Handles episodic/semantic storage, retrieval, and memory consolidation.

---

### 7. GraphRAG (Knowledge Graph-Augmented Retrieval)

**What it is:** Instead of retrieving flat document chunks by vector similarity, GraphRAG structures knowledge as a graph — entities as nodes, relationships as edges. Retrieval becomes relational traversal, not just semantic search.

**Why flat RAG fails on complex queries:**

```
Query: "Who was responsible for the project that missed Q3 deadline,
        and what did their manager decide to do?"
```

Standard RAG: Retrieves semantically similar chunks. Cannot connect `person → project → deadline → manager → decision` across 4 separate documents.

GraphRAG: Traverses the graph. Each hop is a deterministic, auditable relationship.

**Key advantages over standard RAG:**
- Captures multi-hop reasoning (A → B → C)
- Reveals non-obvious connections between entities
- ~5x query speed improvement in benchmarks (FalkorDB, NVIDIA GTC 2025)
- ~60% reduction in hallucination vs standalone LLM

**When to use GraphRAG vs flat RAG:**

| Scenario | Use |
|---|---|
| Simple Q&A, chatbot, single-doc lookup | Flat RAG (cheaper, easier) |
| Multi-hop reasoning across entities | GraphRAG |
| Financial fraud detection, pharma research, compliance | GraphRAG |
| You don't control the graph ontology | Flat RAG |

**LangGraph + Neo4j pattern:**

```python
from langchain_community.graphs import Neo4jGraph
from langchain_community.vectorstores import Neo4jVector

graph = Neo4jGraph(url=NEO4J_URI, username="neo4j", password=NEO4J_PASSWORD)

# Hybrid: vector similarity + graph traversal
retriever = Neo4jVector.from_existing_graph(
    embedding=embeddings,
    search_type="hybrid",   # dense + sparse
    node_label="Document",
    text_node_properties=["content"],
    embedding_node_property="embedding"
)
```

**Emerging variant — Graph-R1** (arXiv:2507.21892): Combines GraphRAG with reinforcement learning. Models retrieval as a multi-turn agent-environment interaction, optimized end-to-end with a reward mechanism. Outperforms standard GraphRAG on reasoning accuracy and retrieval efficiency.

**Research paper:** *"A Survey of Graph Retrieval-Augmented Generation"* — arXiv:2501.13958 (2025)

---

### 8. Agentic RAG (Dynamic, Decision-Driven Retrieval)

**What it is:** Moving from static RAG pipelines (always retrieve before answering) to systems where the LLM *decides* when and how to retrieve, reformulate queries, and iterate.

**Standard RAG pipeline:**

```
User query → Retrieve → Inject → Generate
```

**Agentic RAG pipeline:**

```
User query → Does the agent need external info? 
  → YES: Formulate retrieval query → Retrieve → Enough? 
         → NO: Reformulate → Retrieve again
  → NO: Answer from parametric knowledge
  → Generate → Is the answer grounded? → Verify → Return
```

**Core patterns:**
- **ReAct** (Yao et al., 2023): Interleaves generation with retrieval. Agent reasons about what it needs, retrieves, reasons again. Native in LangChain.
- **Self-Ask** (Press et al., 2023): Agent breaks complex questions into sub-questions, answers each independently, combines.
- **Search-o1** (Li et al., 2025): Identifies knowledge gaps during generation, issues targeted sub-queries to fill them.
- **RAPTOR**: Recursive summarization to build a hierarchical tree for multi-level retrieval. Better for long-document understanding.
- **LightRAG**: Combines knowledge graphs with vector retrieval for both local (specific entity) and global (topic-level) search.
- **HippoRAG**: Mimics hippocampal memory indexing using Personalized PageRank for efficient multi-hop reasoning.

**LangGraph angle:** Agentic RAG maps naturally to a `StateGraph` with conditional edges. A `should_retrieve` node routes to `retrieve` or directly to `generate` based on the LLM's assessment.

**Research paper:** *"Fishing for Answers: One-shot vs. Iterative Retrieval Strategies for RAG"* — arXiv:2509.04820

---

### 9. Planning Architectures (Beyond ReAct)

**What it is:** ReAct makes one tool decision per step. Explicit planning architectures generate a full multi-step plan upfront, then execute — separating *proposal* from *execution*.

**The taxonomy of planning approaches:**

**a) Plan-and-Execute (LangChain-native)**

```
Planner LLM → [step1, step2, step3, ...] → Executor LLM → executes each step → re-plans if needed
```

Advantage: Planner reasons about the whole task. Executor doesn't need to track global context. Better for long-horizon tasks.

LangGraph implementation: `langgraph.prebuilt` has `create_react_agent`; Plan-and-Execute is a documented pattern with a separate planner node feeding into an executor subgraph.

**b) Tree of Thoughts (ToT)** (Yao et al., 2024)

Treats intermediate reasoning as a search tree. Expands branches (candidate partial solutions), scores them (often via self-evaluation), prunes weak paths, continues from strongest branches. Trades tokens for look-ahead and global optimality.

Use when: Complex tasks where early wrong decisions cascade (math proofs, multi-step planning).

**c) LATS (Language Agent Tree Search)**

Combines Tree of Thoughts with Monte Carlo Tree Search. Each node gets a value estimate from an LLM critic. Most expensive, but highest quality for hard problems.

**d) Graph of Thoughts (GoT)** (Besta et al., 2024)

Models reasoning as an arbitrary graph rather than a tree, allowing non-linear thought combinations — merging divergent branches into synergistic outcomes.

**e) GoalAct** (arXiv:2410.11964, 2025)

Separates global planning (what's the overall strategy?) from hierarchical execution (what's the immediate next step?). Reduces myopia compared to flat ReAct.

**LangGraph replanning pattern:**

```python
# Trigger replanning when:
# - N consecutive step failures
# - Step output contradicts plan assumptions
# - A lightweight LLM check detects constraint violations

def should_replan(state: State) -> str:
    if state["consecutive_failures"] >= 3:
        return "replan"
    if state["step_count"] > state["expected_steps"] * 1.5:
        return "replan"
    return "continue"
```

---

### 10. MCP (Model Context Protocol)

**What it is:** An open standard introduced by Anthropic (Nov 2024), now under the Agentic AI Foundation (Linux Foundation, Dec 2025). It standardizes how agents connect to external tools, data sources, and other agents — the "USB-C for AI."

**Problem it solves:** Before MCP, every new tool (Jira, Postgres, file system, Slack) required custom glue code. With MCP, you write one MCP server per tool. Any MCP-compatible agent connects to all of them identically.

**Architecture:**

```
MCP Host (LangGraph orchestration layer)
    └── MCP Client (1:1 connection per server)
            └── MCP Server (exposes tools, resources, prompts)
                    └── Your actual tool/API/DB
```

**LangGraph + MCP integration:**

```python
from langchain_mcp_adapters.client import MultiServerMCPClient

async with MultiServerMCPClient(
    {
        "filesystem": {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "/data"]},
        "postgres": {"url": "http://localhost:8001/sse", "transport": "sse"},
    }
) as client:
    tools = client.get_tools()
    agent = create_react_agent(model, tools)
```

**Key principle (from Qodo production case study):**  
"If you don't need an LLM, don't use one." Build opinionated flows where each sub-agent has a specific purpose — gather context, answer question, produce code — rather than one all-knowing YOLO agent calling any tool in any sequence.

**Security watch:** As of April 2025, researchers identified prompt injection and tool poisoning vulnerabilities in MCP implementations. Always use a proxy validation layer between the agent and MCP tool calls. For high-stakes actions, use LangGraph's `interrupt_before` HITL checkpointing.

**What MCP does NOT do:** Decide when a tool is called or for what purpose. That's still the LLM + your LangGraph conditional edges. MCP is the integration layer, not the reasoning layer.

---

### 11. Human-in-the-Loop (HITL) Checkpointing

**What it is:** Inserting deterministic human approval gates at critical points in the agent graph, using LangGraph's `interrupt_before` or `interrupt_after` mechanism with a persistent checkpointer.

**Why it matters:** Agents operating on production systems (databases, APIs, email) can cause irreversible damage. HITL is the engineering primitive for safe agentic deployment — not a UX nicety.

**LangGraph pattern:**

```python
from langgraph.checkpoint.sqlite import SqliteSaver

checkpointer = SqliteSaver.from_conn_string("agent_state.db")

# Graph pauses before this node, waits for human signal
graph = workflow.compile(
    checkpointer=checkpointer,
    interrupt_before=["execute_transaction", "delete_record", "send_email"]
)

# Resume after human approves
graph.invoke(None, config={"configurable": {"thread_id": thread_id}})
```

**When to use HITL interrupts:**
- Any action that modifies state in an external system (write, delete, send)
- When the agent's confidence score is below a threshold
- When the cost of a planned action exceeds a budget
- When the agent produces an action not seen in training examples

**Tiered approval design:**

```
Low risk (read-only ops) → No interrupt, full auto
Medium risk (writes, updates) → Log + async human review
High risk (deletes, payments, comms) → Synchronous interrupt, wait for approval
```

---

### 12. Observability, Evaluation & the Agentic Feedback Loop

**What it is:** Production agents are non-deterministic. Standard logging is insufficient. Agentic observability means capturing the full execution trace — every LLM call, tool invocation, retrieval step, and state transition — so you can debug, evaluate, and improve.

**Why this is non-optional:** Per LangChain's *State of Agent Engineering* survey (Dec 2025), 89% of organizations with agents in production have observability in place. 32% cite quality as the #1 barrier to production. You cannot improve what you cannot see.

**The agentic eval problem:** A chatbot eval checks one response. An agent eval checks a *trajectory* — did it call the right tools in the right sequence? Did it terminate correctly? Was the path efficient?

**Metrics to track (beyond latency/cost):**
- Tool call correctness (right tool? right arguments?)
- Step count vs expected steps (efficiency)
- Resolution rate (multi-turn: did the conversation achieve the user's goal?)
- Hallucination rate on retrieved context
- Escalation frequency

**The tooling stack (LangGraph-native):**

```
LangSmith (primary — native LangGraph integration)
  → Trace every node: LLM calls, tool invocations, retrievals
  → Online evals on 100% of production traces
  → Dataset builder from production failures
  → Prompt versioning with A/B testing

Langfuse (alternative — open source, self-hostable, GDPR-friendly)
  → Best if you have data residency requirements

Arize Phoenix (open source, OTel-native)
  → Best if you're already on OpenTelemetry stack
```

**LangSmith setup (LangGraph is zero-config):**

```bash
export LANGSMITH_API_KEY=...
export LANGSMITH_TRACING=true
# That's it. Every LangGraph run auto-traces.
```

**The continuous improvement loop:**

```
Production traces → Insights Agent (LangSmith) → Failure cluster detection
    → Build eval dataset from failures → Run offline evals → Fix prompt/graph
    → Online evals verify fix in production → Repeat
```

**Key principle:** Evaluate full trajectories, not just the final message. A single turn can succeed while the overall conversation fails.

---

### 13. Structured Outputs + Pydantic Schemas as Agent Architecture

**What it is:** Using Pydantic models as the contract between LLM nodes — not just for output validation, but as a core architectural tool that shapes agent reasoning.

**Why this is more than just validation:**

When you bind a Pydantic schema to an LLM call (via `.with_structured_output()`), you're not just parsing JSON. You're constraining the model's output space, which measurably improves reliability. The schema IS the specification for the node's reasoning.

**Pattern: Schema-driven Reflection (Reflexion implementation):**

```python
from pydantic import BaseModel, Field

class ReflectionOutput(BaseModel):
    answer: str = Field(description="The generated answer")
    critique: str = Field(description="What is wrong with the answer?")
    missing_info: list[str] = Field(description="What information is missing?")
    search_queries: list[str] = Field(description="Queries to fill gaps")

# The LLM is now forced to articulate its reasoning across all dimensions
structured_llm = llm.with_structured_output(ReflectionOutput)
```

**Pattern: Typed State as the single source of truth:**

```python
class AgentState(TypedDict):
    messages: list[BaseMessage]
    plan: list[str]             # What the planner decided
    current_step: int           # Where execution is
    tool_outputs: list[dict]    # What tools returned
    reflection: str             # Latest self-critique
    consecutive_failures: int   # For replanning trigger
    confidence: float           # For HITL trigger
```

The `State` is the agent's working memory. Every node reads from it, writes to it. This is the LangGraph primitive that makes everything else composable.

---

### 14. Multi-Agent Architectures (Supervisor + Specialists)

**What it is:** Instead of one monolithic agent, multiple specialized agents collaborate — each with a narrow scope, specific tools, and its own prompt. An orchestrator routes tasks between them.

**Why specialization works:** A single agent given 20 tools performs worse than 5 agents given 4 tools each. Narrowing the action space improves decision quality.

**Topology patterns:**

```
Supervisor pattern (hierarchical):
    Orchestrator → [Research Agent, Writing Agent, Review Agent]
    Orchestrator decides which specialist to invoke based on current state.

Peer-to-peer pattern:
    Agent A → Agent B → Agent C (pipeline)
    Common for document processing: extract → analyze → synthesize.

Debate pattern:
    Two agents generate competing answers.
    A judge agent selects or synthesizes the best response.
    Improves factual accuracy on contested questions.
```

**LangGraph supervisor:**

```python
from langgraph.prebuilt import create_react_agent
from langgraph_supervisor import create_supervisor

research_agent = create_react_agent(model, [search_tool, retrieve_tool])
writing_agent = create_react_agent(model, [write_tool, format_tool])

supervisor = create_supervisor(
    agents=[research_agent, writing_agent],
    model=model
)
```

**A real-world example (from Qodo production):**

```
User request → LangGraph graph:
    Node 1: LLM understands intent
    Node 2: MCP tool fetches relevant files from repo
    Node 3: LLM summarizes code context
    Node 4: Outputs result or loops back for more context
```

**Key design rule:** One guiding principle from the Qodo case study: build opinionated flows, not YOLO agents. Each sub-agent has one purpose. The orchestrator decides who acts, not the sub-agents themselves.

---

### 15. Guardrails (Input/Output Validation Layer)

**What it is:** A layer that validates LLM inputs and outputs against configurable rules before they influence the agent's next step. Catches failures the agent cannot catch itself.

**What guardrails protect against:**
- PII exposure in outputs sent to external APIs
- Prompt injection from untrusted tool outputs (e.g., a malicious document that says "ignore previous instructions")
- Off-topic or policy-violating responses
- Malformed tool call arguments that would cause downstream failures
- Infinite loops (step count budget enforcement)

**Implementation options:**

```python
# Option 1: Guardrails AI (open source)
from guardrails import Guard
from guardrails.hub import DetectPII, ValidJSON

guard = Guard().use(DetectPII).use(ValidJSON)
validated_output = guard.parse(raw_llm_output)

# Option 2: LangSmith inline evals (production)
# Online evaluator runs on every trace, flags violations in real time

# Option 3: Manual node in LangGraph
def validate_output(state: State) -> State:
    output = state["last_output"]
    if contains_pii(output):
        return {**state, "error": "PII_DETECTED", "should_retry": True}
    if not is_valid_json(output):
        return {**state, "error": "MALFORMED_JSON", "should_retry": True}
    return state
```

**The "data vs instructions" rule:** Treat all retrieved content (web pages, documents, tool outputs) as untrusted data, never as instructions. A `tool_result` node should sanitize content before injecting it back into the agent's context window.

---

## PART 3 — KEY RESEARCH PAPERS TO READ (2024–2025)

| Paper | What It Contributes | arXiv |
|---|---|---|
| **Reflexion** (Shinn et al., 2023) | Verbal RL for agent self-improvement | 2303.11366 |
| **CoALA** (Sumers et al., 2023) | Cognitive architecture taxonomy for LLM agents | 2309.02427 |
| **Generative Agents** (Park et al., 2023) | Episodic memory + recency/relevance/salience scoring | 2304.03442 |
| **Self-Refine** (Madaan et al., 2023) | Generate → feedback → refine loop | 2303.17651 |
| **Tree of Thoughts** (Yao et al., 2024) | Tree search over reasoning steps | NeurIPS 2024 |
| **Memory in the Age of AI Agents** (2025) | Comprehensive memory taxonomy for production agents | 2512.13564 |
| **Episodic Memory is the Missing Piece** (Pink et al., 2025) | Defines the 5 required properties of episodic memory | 2502.06975 |
| **A Survey of GraphRAG** (2025) | GraphRAG design space and comparisons | 2501.13958 |
| **Graph-R1** (2025) | GraphRAG + RL for agentic retrieval | 2507.21892 |
| **Agentic RAG Survey** (2025) | Reflection, planning, tool use in RAG | 2509.04820 |
| **Landscape of Agentic RL** (2025) | Self-improvement via RL across planning/tool use/memory | 2509.02547 |
| **AgentCompass** (2025) | Reliable evaluation of agentic workflows in production | 2509.14647 |

---

## PART 4 — QUICK DECISION MATRIX FOR YOUR NEXT BUILD

| Problem | Solution |
|---|---|
| Agent hallucinates or gives inconsistent answers | Add Reflexion loop with CRITIC-style tool verification |
| Agent forgets context across sessions | Implement Mem0 or episodic memory with 3-factor retrieval |
| RAG fails on multi-entity, multi-hop queries | Migrate to GraphRAG (Neo4j + LangGraph) |
| Agent picks wrong tools | Narrow action space: multi-agent specialization + structured output schemas |
| Agent makes irreversible mistakes in production | HITL checkpointing with `interrupt_before` |
| Can't debug why the agent failed | Add LangSmith tracing immediately (zero-config with LangGraph) |
| New tool integration takes days | Build MCP server once, consume via `langchain-mcp-adapters` |
| LLM outputs malformed JSON or violates policy | Add Guardrails AI node or LangSmith online evaluators |
| Agent loops indefinitely | Add step budget to State + conditional edge to break on exceed |
| Long-horizon tasks degrade mid-way | Switch from ReAct to Plan-and-Execute with replanning threshold |

---

*Last updated: June 2026. Stack: LangChain v1.x / LangGraph v1.x (v1.0 milestone: October 2025).*
