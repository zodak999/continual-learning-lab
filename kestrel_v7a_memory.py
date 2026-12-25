from datetime import datetime, timezone
import json
import os
import re
import urllib.error
import urllib.request

MEMORY_FILE = "kestrel_v7a_memory.json"
RECON_SURPRISE_THRESH = 0.50


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def norm_key(text):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s\-_]", "", text.lower())).strip()


# 1. PERSISTENT COGNITIVE MEMORY ENGINE (NEUROGENESIS + SELECTIVE RECONSOLIDATION)
class KestrelMemoryEngine:
    def __init__(self, path=MEMORY_FILE, persist=True):
        self.path = path
        self.persist = persist
        self.nodes = {}  # key = "domain::subject::predicate" -> node dict
        self.event_log = []
        if self.persist and os.path.exists(self.path):
            self.load()

    def _make_key(self, domain, subject, predicate):
        return f"{norm_key(domain)}::{norm_key(subject)}::{norm_key(predicate)}"

    def save(self):
        if not self.persist:
            return
        data = {"nodes": self.nodes, "event_log": self.event_log[-100:]}
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def load(self):
        with open(self.path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.nodes = data.get("nodes", {})
        self.event_log = data.get("event_log", [])

    def observe(self, domain, subject, predicate, value, source="user", verbose=True):
        """
        Two-stage cognitive continual learning:
          - Unseen (domain, subject, predicate) -> [MEMORY NEUROGENESIS]
          - Known & consistent                  -> [CONSOLIDATION] (confidence up, frozen)
          - Known & contradicted (surprise)     -> [BELIEF RECONSOLIDATION] (in-place surgical rewrite)
        """
        key = self._make_key(domain, subject, predicate)
        clean_val = value.strip()
        ts = utc_now()

        # STAGE 1: NOVELTY -> MEMORY NEUROGENESIS
        if key not in self.nodes:
            self.nodes[key] = {
                "domain": domain.strip(),
                "subject": subject.strip(),
                "predicate": predicate.strip(),
                "value": clean_val,
                "confidence": 0.90,
                "status": "CONSOLIDATED",
                "version": 1,
                "updated_at": ts,
                "history": [],
            }
            msg = f"[MEMORY NEUROGENESIS] Stored ({domain}) {subject} | {predicate} = {clean_val}"
            self.event_log.append({"ts": ts, "event": "NEUROGENESIS", "key": key, "value": clean_val})
            self.save()
            if verbose:
                print(f"  >>> {msg}")
            return "NEUROGENESIS", msg

        node = self.nodes[key]

        # CONSISTENT OBSERVATION -> REINFORCE & KEEP CONSOLIDATED
        if norm_key(node["value"]) == norm_key(clean_val):
            node["confidence"] = min(0.99, round(node["confidence"] + 0.03, 3))
            node["updated_at"] = ts
            msg = f"[CONSOLIDATION] Confirmed ({node['domain']}) {node['subject']} | {node['predicate']} = {node['value']}"
            self.save()
            if verbose:
                print(f"  >>> {msg}")
            return "CONFIRMED", msg

        # STAGE 2: PREDICTION ERROR / CONTRADICTION -> SELECTIVE BELIEF RECONSOLIDATION
        surprise = round(node["confidence"], 3)
        if surprise >= RECON_SURPRISE_THRESH:
            old_val = node["value"]
            node["history"].append(
                {
                    "old_value": old_val,
                    "version": node["version"],
                    "superseded_at": ts,
                    "surprise": surprise,
                    "source": source,
                }
            )
            node["value"] = clean_val
            node["version"] += 1
            node["confidence"] = 0.92
            node["updated_at"] = ts

            other_count = len(self.nodes) - 1
            msg = (
                f"[BELIEF RECONSOLIDATION] Surprise={surprise:.2f} on '{node['subject']} ({node['predicate']})'! "
                f"Rewired '{old_val}' -> '{clean_val}' (v{node['version']}) | "
                f"{other_count} other memories untouched"
            )
            self.event_log.append(
                {
                    "ts": ts,
                    "event": "RECONSOLIDATE",
                    "key": key,
                    "old_value": old_val,
                    "new_value": clean_val,
                    "surprise": surprise,
                }
            )
            self.save()
            if verbose:
                print(f"  >>> {msg}")
            return "RECONSOLIDATE", msg

        return "IGNORED", "Low-surprise observation ignored."

    def recall(self, query, top_k=5):
        """Retrieve relevant active beliefs via normalized token overlap."""
        q_tokens = set(re.findall(r"[a-z0-9\-_]+", query.lower()))
        stopwords = {"what", "who", "where", "is", "are", "the", "of", "in", "on", "to", "for", "my", "do", "you", "know", "about"}
        q_core = q_tokens - stopwords or q_tokens

        scored = []
        for node in self.nodes.values():
            text = f"{node['domain']} {node['subject']} {node['predicate']} {node['value']}".lower()
            n_tokens = set(re.findall(r"[a-z0-9\-_]+", text))
            overlap = len(q_core & n_tokens)
            if overlap > 0:
                score = overlap / max(1, len(q_core))
                scored.append((score, node))

        scored.sort(key=lambda x: (-x[0], -x[1]["version"]))
        return [n for _, n in scored[:top_k]]

    def exact_lookup(self, domain, subject, predicate):
        key = self._make_key(domain, subject, predicate)
        node = self.nodes.get(key)
        return node["value"] if node else None


# 2. AUTOMATED 4-PHASE COGNITIVE CONTINUAL LEARNING BENCHMARK
def run_cognitive_benchmark():
    print("=== KESTREL-7A | COGNITIVE CONTINUAL MEMORY BENCHMARK ===")
    mem = KestrelMemoryEngine(persist=False)

    domains = {
        "PHYSICS": [
            ("Moon", "gravity", "1.62 m/s^2"),
            ("Mars", "gravity", "3.71 m/s^2"),
            ("Earth", "gravity", "9.81 m/s^2"),
            ("Jupiter", "gravity", "24.80 m/s^2"),
        ],
        "OPS": [
            ("Valkyrie Station", "primary fuel", "Hydrazine-9"),
            ("Valkyrie Station", "commander", "Commander Orin"),
            ("Valkyrie Station", "docking code", "DELTA-77"),
            ("Valkyrie Station", "orbit", "Europa-High"),
        ],
        "MISSION": [
            ("Kestrel Lab", "core goal", "Human-like continual intelligence"),
            ("Kestrel-5B", "parameter count", "3,750 params"),
            ("Kestrel-6", "routing signal", "Free-Energy prediction error"),
            ("Base Trunk", "update rule", "Frozen after Phase 0"),
        ],
    }

    def eval_domain(dom_name, truth_list):
        hits = sum(1 for s, p, v in truth_list if mem.exact_lookup(dom_name, s, p) == v)
        return hits, len(truth_list)

    # Phases 1-3: Sequential domain acquisition
    for dom_name, facts in domains.items():
        for s, p, v in facts:
            mem.observe(dom_name, s, p, v, source="stream", verbose=False)
        scores = [eval_domain(d, fl) for d, fl in domains.items()]
        summary = " | ".join(f"{d}: {h}/{t}" for (d, _), (h, t) in zip(domains.items(), scores))
        print(f"After {dom_name:<8} ({len(mem.nodes):2d} beliefs) -> {summary}")

    # Phase 4: SILENT FACT MUTATION in OPS (2 facts silently flip!)
    print("\n--- SILENT FACT MUTATION IN DOMAIN 'OPS' (Fuel & Docking Code Flip!) ---")
    mutated_ops = [
        ("Valkyrie Station", "primary fuel", "Cryo-Methane-4"),
        ("Valkyrie Station", "commander", "Commander Orin"),
        ("Valkyrie Station", "docking code", "OMEGA-99"),
        ("Valkyrie Station", "orbit", "Europa-High"),
    ]

    pre_hits, pre_tot = eval_domain("OPS", mutated_ops)
    print(f"Before Reconsolidation -> OPS(MUT): {pre_hits}/{pre_tot}")

    for s, p, v in mutated_ops:
        mem.observe("OPS", s, p, v, source="live_telemetry", verbose=True)

    p_h, p_t = eval_domain("PHYSICS", domains["PHYSICS"])
    o_h, o_t = eval_domain("OPS", mutated_ops)
    m_h, m_t = eval_domain("MISSION", domains["MISSION"])
    bwt = (((p_h - p_t) + (m_h - m_t)) / (p_t + m_t)) * 100.0

    print(
        f"After RECON  ({len(mem.nodes):2d} beliefs, ZERO bloat) -> "
        f"PHYSICS: {p_h}/{p_t} | OPS(MUT): {o_h}/{o_t} | MISSION: {m_h}/{m_t}"
    )
    print(f"Final Accuracy: {100.0*(p_h+o_h+m_h)/(p_t+o_t+m_t):.1f}% | Unaffected Domains BWT: {bwt:+.1f}%\n")


# 3. OPTIONAL GEMINI VOICE BOX GROUNDED IN PERSISTENT MEMORY
class CognitiveVoice:
    def __init__(self):
        self.api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        self.model = os.environ.get("GEMINI_MODEL", "gemini-helium").strip()

    def available(self):
        return bool(self.api_key)

    def answer(self, user_text, recalled_nodes, action_note=""):
        if not self.api_key:
            return self._fallback(recalled_nodes, action_note)

        mem_json = json.dumps(recalled_nodes, indent=2)
        sys_prompt = (
            "You are Kestrel-7A, a continual-learning AI with a persistent JSON memory graph. "
            "Answer concisely in first person using ONLY the retrieved memories and live action note below. "
            "If a belief was reconsolidated (version > 1), you can mention what changed from its history.\n"
            f"Retrieved active memories:\n{mem_json}"
        )
        prompt = user_text if not action_note else f"{user_text}\n[Memory Engine Event: {action_note}]"

        thinking_level = (
            "MINIMAL"
            if any(tag in self.model for tag in ("helium", "3.6", "3.5", "3.1-flash-lite"))
            else "LOW"
        )
        payload = {
            "systemInstruction": {"parts": [{"text": sys_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"thinkingConfig": {"thinkingLevel": thinking_level}},
        }
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        try:
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json", "x-goog-api-key": self.api_key},
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                parts = data["candidates"][0]["content"].get("parts", [])
                text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
                return text or self._fallback(recalled_nodes, action_note)
        except Exception as exc:
            return f"[Gemini fallback: {exc}]\n" + self._fallback(recalled_nodes, action_note)

    def _fallback(self, recalled_nodes, action_note):
        if action_note:
            return action_note
        if not recalled_nodes:
            return "Nothing in persistent memory matches that yet. Teach me with: remember: [Domain] Subject | Predicate | Value"
        lines = ["Recalled from persistent memory:"]
        for n in recalled_nodes:
            hist = f" (updated v{n['version']}, was '{n['history'][-1]['old_value']}')" if n["history"] else ""
            lines.append(f"  - [{n['domain']}] {n['subject']} | {n['predicate']} = {n['value']}{hist}")
        return "\n".join(lines)


def parse_teach_command(text):
    """
    Supports:
      1) remember: [Domain] Subject | Predicate | Value
      2) remember: Subject | Predicate | Value
      3) remember that <subject> is <value>  /  actually <subject> is <value>
    """
    raw = text.strip()
    m_pipe = re.match(
        r"^(?:remember|learn|update|set)\s*:?\s*(?:\[([^\]]+)\]\s*)?([^|]+)\|([^|]+)\|(.+)$",
        raw,
        flags=re.IGNORECASE,
    )
    if m_pipe:
        dom = (m_pipe.group(1) or "GENERAL").strip().upper()
        return dom, m_pipe.group(2).strip(), m_pipe.group(3).strip(), m_pipe.group(4).strip()

    m_nat = re.match(
        r"^(?:remember(?:\s+that)?|actually,?|correction:?|update:?)\s+(.+?)\s+(?:is|are|=)\s+(.+)$",
        raw,
        flags=re.IGNORECASE,
    )
    if m_nat:
        return "GENERAL", m_nat.group(1).strip(), "is", m_nat.group(2).strip()

    return None


def main():
    run_cognitive_benchmark()

    mem = KestrelMemoryEngine(path=MEMORY_FILE, persist=True)
    voice = CognitiveVoice()

    print("=" * 76)
    print(f"  KESTREL-7A PERSISTENT MEMORY CONSOLE  ({len(mem.nodes)} memories loaded from {MEMORY_FILE})")
    print(f"  Voice Box: {'GEMINI (' + voice.model + ')' if voice.available() else 'Built-in Local Memory Engine'}")
    print("  Commands:")
    print("    • remember: [OPS] Valkyrie | fuel | Hydrazine-9")
    print("    • remember: [OPS] Valkyrie | fuel | Cryo-Methane-4   (triggers Reconsolidation!)")
    print("    • remember that my goal is building continual ASI")
    print("    • memory | history | benchmark | exit")
    print("=" * 76)

    while True:
        try:
            user_text = input("\nYou > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nKestrel-7A > Memories saved to disk. See you next session.")
            break

        if not user_text:
            continue
        low = user_text.lower()
        if low in ("exit", "quit", "bye"):
            print("Kestrel-7A > Memories saved to disk. See you next session.")
            break
        if low == "benchmark":
            run_cognitive_benchmark()
            continue
        if low == "memory":
            if not mem.nodes:
                print("Kestrel-7A > Persistent memory is empty. Teach me something!")
            else:
                for n in mem.nodes.values():
                    tag = f"v{n['version']}" + (" [RECONSOLIDATED]" if n["version"] > 1 else "")
                    print(f"  [{n['domain']}] {n['subject']} | {n['predicate']} = {n['value']} ({tag})")
            continue
        if low == "history":
            if not mem.event_log:
                print("Kestrel-7A > No memory events logged yet.")
            else:
                for ev in mem.event_log[-10:]:
                    print(f"  {ev['ts']} | {ev['event']:<13} | {ev}")
            continue

        parsed = parse_teach_command(user_text)
        if parsed:
            dom, subj, pred, val = parsed
            _, note = mem.observe(dom, subj, pred, val, source="user", verbose=True)
            recalled = mem.recall(f"{subj} {pred}")
            print(f"Kestrel-7A > {voice.answer(user_text, recalled, action_note=note)}")
        else:
            recalled = mem.recall(user_text)
            print(f"Kestrel-7A > {voice.answer(user_text, recalled)}")


if __name__ == "__main__":
    main()