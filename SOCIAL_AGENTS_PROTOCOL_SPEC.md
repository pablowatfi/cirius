# SOCIAL_AGENTS_PROTOCOL_SPEC.md
# Social Agents – Privacy-Preserving Domain-Specific Agent Protocol
## Version 1.1

---

# 0. PURPOSE

This document defines the complete technical specification for a privacy-preserving, domain-specific agent protocol, initially focused on social and hobby matching.

The system enables:

- Independent local agents (one per user)
- Privacy-preserving discovery via a central registry
- Scalable prefiltering using ANN and LSH
- Bilateral similarity verification
- Controlled negotiation with strict safety constraints
- Manual contact exchange upon mutual agreement

The system must be scalable, privacy-first, modular, and extensible.

---

# 1. CORE PRINCIPLES

1. **Data Sovereignty**
   All sensitive data (profile, descriptions, photos) must remain local.

2. **No Raw Leakage**
   Agents must never expose raw attributes, raw descriptions, or raw embeddings.

3. **Constrained Outputs**
   Agents may only return:
   - `true`
   - `false`
   - `unknown`
   - `low | medium | high` (similarity buckets only)

4. **Scalability**
   Discovery must not require O(N²) comparisons.

5. **Layered Filtering**
   Discovery → Bilateral Similarity → Negotiation → Agreement.

6. **Anti-Probing**
   One question per category per session, plus privacy budget enforcement.

---

# 2. SYSTEM COMPONENTS

## 2.1 Local Agent

Each agent runs independently on the user’s machine as a separate process.

Example:

```
python -m agent_app --port 8001
python -m agent_app --port 8002
```

Each instance must maintain its own local storage.

Responsibilities:

- Store profile and preferences locally
- Compute embeddings
- Generate LSH signatures
- Register with registry
- Perform similarity probe
- Run negotiation protocol
- Enforce privacy policy

Agents must never share memory or files.

---

## 2.2 Registry Service

Central lightweight discovery service.

Responsibilities:

- Store agent URLs
- Store LSH signatures
- Optionally store normalized embeddings
- Maintain ANN index
- Return candidate shortlist
- Never store raw text

Registry must not return numeric similarity values.

---

## 2.3 Optional Shared Local LLM

Used only for semantic evaluation.

LLM must:

- Never return free-form text
- Be strictly validated
- Only return `true` / `false` / `unknown`

---

# 3. DOMAIN (INITIAL SCOPE)

Domain: Social / Hobby Matching (example: kitesurfing)

Structured traits (local only):

- `hobbies: list[str]`
- `skill_level_kitesurf: enum`
- `travel_preference: enum`
- `city: str`
- `lifestyle_tags: list[str]`

None of these values may be returned raw to other agents.

---

# 4. EMBEDDING SYSTEM

Each agent computes two embeddings:

- `active_embedding` → who I am / what I offer
- `passive_embedding` → who I seek

Embeddings must:

- Use a fixed, versioned model
- Be deterministic
- Be L2-normalized

Example embedding model version:

```
embed_model = "bge-small-en-v1.5"
```

Raw descriptions must never leave the device.

---

# 5. LSH (LOCALITY-SENSITIVE HASHING)

## 5.1 Purpose

Provide approximate similarity for registry filtering while preserving privacy.

## 5.2 Global Parameters

All agents must use identical configuration:

```
LSH_VERSION = "v1"
LSH_BITS = 128
LSH_RANDOM_SEED = 42
```

Hyperplanes must be generated deterministically from the seed.

## 5.3 Signature Computation

For each embedding:

```
bit_i = 1 if dot(embedding, hyperplane_i) >= 0 else 0
```

Concatenate bits to produce a 128-bit signature.

Each agent computes:

- `active_lsh_signature`
- `passive_lsh_signature`

Registry stores signatures only (never text).

---

# 6. ANN (APPROXIMATE NEAREST NEIGHBOR)

## 6.1 Purpose

Avoid scanning all agents during discovery.

## 6.2 Index Options

Registry should implement:

- HNSW (preferred)
- Annoy (acceptable for MVP)

## 6.3 Stored Data

Registry may store:

- `active_embedding`
- `passive_embedding`

Embeddings must be:

- normalized
- versioned
- not linked to raw text

---

# 7. DISCOVERY PROCESS

## 7.1 Registration

Registry stores:

- `agent_url`
- `domain`
- `active_lsh_signature`
- `passive_lsh_signature`
- optional embeddings
- `lsh_version`

Raw descriptions must never be stored.

---

## 7.2 Candidate Search

Agent A sends `passive_embedding` to registry.

Registry performs:

1. ANN search to retrieve top K candidates.
2. LSH Hamming distance filter.
3. Returns shortlist of candidate URLs.

Recommended defaults:

```
K = 50
HAMMING_THRESHOLD = 32
```

Registry must not return numeric similarity scores.

---

# 8. BILATERAL SIMILARITY PROBE

Before negotiation begins:

Agent A sends `passive_embedding` to Agent B.

Agent B computes:

```
cosine(A.passive_embedding, B.active_embedding)
```

Agent B returns:

```
similarity_bucket = "low" | "medium" | "high"
```

No numeric similarity allowed.

Negotiation proceeds only if both directions return `"high"`.

---

# 9. NEGOTIATION PROTOCOL

## 9.1 Roles

- Active Agent (initiator)
- Passive Agent (responder)

## 9.2 Categories (Versioned)

Example categories:

- `activity`
- `skill_level`
- `location_travel`
- `lifestyle`
- `personality`

## 9.3 Category Rule

Passive agent must allow only:

- 1 question per category per session.

If repeated:

Return `"unknown"` with reason `CATEGORY_LIMIT`.

## 9.4 Privacy Budget

Each session starts with:

```
privacy_budget_total = 10
```

Each question consumes cost.

If budget exhausted:

Return `"unknown"` with reason `BUDGET_EXHAUSTED`.

---

## 9.5 Question Format

Fields:

- `session_id`
- `category`
- `question`
- `cost`

---

## 9.6 Allowed Response Format

Fields:

- `result: true | false | unknown`
- `reason_code`

No explanations permitted.

---

# 10. LLM USAGE

LLM may be used locally for semantic evaluation.

Example question:

"Does this person enjoy kitesurfing at least occasionally?"

LLM must:

- Receive only local profile data
- Return only `true | false | unknown`

Any other output must be coerced to `unknown`.

---

# 11. AGREEMENT

Agreement occurs if:

1. Bilateral similarity probe = `"high"` (both directions)
2. Active agent’s mandatory categories satisfied
3. Passive agent runs local evaluation and accepts

Then contact exchange occurs.

---

# 12. CONTACT HANDOFF

Only contact endpoints exchanged:

- Telegram handle
- WhatsApp number
- Email

No additional profile data shared.

---

# 13. SECURITY REQUIREMENTS

Registry must:

- Store no raw text
- Return no numeric similarity

Agents must:

- Enforce one-question-per-category
- Enforce privacy budget
- Never expose raw attribute values
- Validate LLM outputs strictly

---

# 14. VERSIONING

The following must be versioned:

- Protocol version
- Embedding model version
- LSH version
- Category schema version

---

# 15. FUTURE EXTENSIONS (OUT OF SCOPE)

- Decentralized discovery
- Secure multiparty cosine similarity
- Differential privacy
- Cryptographic identity
- Marketplace negotiation logic

---

# END OF SPEC
