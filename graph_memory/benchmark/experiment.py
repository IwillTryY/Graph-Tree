"""Long-document QA benchmark experiment."""

from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional
from model.inference import GraphMemoryInference
import time
import csv
import json
import os
import numpy as np
import config


@dataclass(frozen=True)
class BenchmarkQuestion:
    question: str
    expected_keyword: str
    category: str


CHECKPOINT_FILE = "benchmark_checkpoint.json"
EMBEDDINGS_CACHE_DIR = "embedding_cache"


class BenchmarkExperiment:
    """Runs long-document QA benchmark comparing baselines vs graph memory."""

    def __init__(self):
        """Initialize experiment."""
        self.inference = GraphMemoryInference()
        os.makedirs(EMBEDDINGS_CACHE_DIR, exist_ok=True)

    # ------------------------------------------------------------------ #
    #  Facts & questions                                                   #
    # ------------------------------------------------------------------ #

    def _deep_facts(self) -> List[Tuple[str, BenchmarkQuestion]]:
        facts: List[Tuple[str, BenchmarkQuestion]] = [
            ("AnswerKey: KITEFISH. The vault code for Project HORIZON is KITEFISH.", BenchmarkQuestion("What is the vault code for Project HORIZON?", "KITEFISH", "fact")),
            ("AnswerKey: ZORBLAX. NeuralCorp was founded by Zorblax Quindle.", BenchmarkQuestion("Who founded NeuralCorp?", "ZORBLAX", "fact")),
            ("AnswerKey: VERMILION. The internal color codename for Release 7 was Vermilion.", BenchmarkQuestion("What was the internal color codename for Release 7?", "VERMILION", "fact")),
            ("AnswerKey: ORCHID-19. The emergency rotation phrase is ORCHID-19.", BenchmarkQuestion("What is the emergency rotation phrase?", "ORCHID-19", "fact")),
            ("AnswerKey: LATTICE. The memory layer is nicknamed LATTICE in the design notes.", BenchmarkQuestion("What is the nickname of the memory layer?", "LATTICE", "fact")),
            ("AnswerKey: 17-ALPHA. The audit channel identifier is 17-ALPHA.", BenchmarkQuestion("What is the audit channel identifier?", "17-ALPHA", "fact")),
            ("AnswerKey: QUARTZ. The secure enclave's codename is QUARTZ.", BenchmarkQuestion("What is the secure enclave codename?", "QUARTZ", "fact")),
            ("AnswerKey: BLUEWREN. The test account used for canary traffic is BLUEWREN.", BenchmarkQuestion("What is the test account used for canary traffic?", "BLUEWREN", "fact")),
            ("AnswerKey: KEYSET-4097. The number of keys in the final rotation set is KEYSET-4097.", BenchmarkQuestion("How many keys are in the final rotation set?", "KEYSET-4097", "fact")),
            ("AnswerKey: NOVA-SHIELD. The incident response playbook is titled NOVA-SHIELD.", BenchmarkQuestion("What is the incident response playbook titled?", "NOVA-SHIELD", "fact")),
            ("AnswerKey: MAPLE. The backup store's nickname is MAPLE.", BenchmarkQuestion("What is the backup store nickname?", "MAPLE", "fact")),
            ("AnswerKey: SIGMA-VAULT. The archival partition is called SIGMA-VAULT.", BenchmarkQuestion("What is the archival partition called?", "SIGMA-VAULT", "fact")),
            ("AnswerKey: ECHO-LINE. The replication line is labeled ECHO-LINE.", BenchmarkQuestion("What is the replication line labeled?", "ECHO-LINE", "fact")),
            ("AnswerKey: WDI-73. The watchdog interval is WDI-73 seconds.", BenchmarkQuestion("What is the watchdog interval in seconds?", "WDI-73", "fact")),
            ("AnswerKey: REDWOOD. The long-term dataset is tagged REDWOOD.", BenchmarkQuestion("What is the long-term dataset tag?", "REDWOOD", "fact")),
            ("AnswerKey: TUNGSTEN. The integrity checksum keyword is TUNGSTEN.", BenchmarkQuestion("What is the integrity checksum keyword?", "TUNGSTEN", "fact")),
            ("AnswerKey: HALCYON. The deployment train is named HALCYON.", BenchmarkQuestion("What is the deployment train name?", "HALCYON", "fact")),
            ("AnswerKey: M0DULUS. The prototype branch was named M0DULUS.", BenchmarkQuestion("What was the prototype branch name?", "M0DULUS", "fact")),
            ("AnswerKey: REVIEW-2029. The next review year in the appendix is REVIEW-2029.", BenchmarkQuestion("What is the next review year in the appendix?", "REVIEW-2029", "fact")),
            ("AnswerKey: PEBBLE. The smallest unit in the memory index is called a PEBBLE.", BenchmarkQuestion("What is the smallest unit in the memory index called?", "PEBBLE", "fact")),
        ]
        return facts

    def _filler_sentence_tokens(self, seed: int) -> List[str]:
        variants = [
            "The manuscript contains extensive procedural notes and incidental observations.",
            "Multiple drafts were created, merged, and revised to improve clarity and consistency.",
            "The team documented experiments, assumptions, and open questions for later review.",
            "Meetings were summarized with action items and follow-up tasks for different groups.",
            "Several paragraphs describe background context without revealing the key answers.",
        ]
        sentence = variants[seed % len(variants)]
        padding = " ".join(
            [
                "Additional notes were added to preserve narrative continuity across sections.",
                "The document continues with repetitive descriptions to increase overall length.",
                "Readers are reminded that the important facts appear much later in the text.",
                "The narrative references systems, vaults, audits, and deployments in passing.",
            ]
            * 6
        )
        return (sentence + " " + padding).split()

    def generate_test_tokens(
        self,
        target_tokens: int,
        facts_at_token: int,
        tail_tokens: int = 20000,
        inject_contradictions: bool = False,
    ) -> List[str]:
        if target_tokens < facts_at_token + tail_tokens:
            target_tokens = facts_at_token + tail_tokens

        tokens: List[str] = []

        if inject_contradictions:
            tokens.extend(
                "AnswerKey: KITEFISH. NOTE: earlier draft incorrectly stated the vault code was BADGERMINT.".split()
            )
            tokens.extend(self._filler_sentence_tokens(seed=1))

        seed = 0
        while len(tokens) < facts_at_token:
            tokens.extend(self._filler_sentence_tokens(seed=seed))
            seed += 1

        facts = self._deep_facts()
        facts_tokens = " ".join([s for (s, _q) in facts]).split()
        tokens.extend(facts_tokens)

        while len(tokens) < target_tokens:
            tokens.extend(self._filler_sentence_tokens(seed=seed))
            seed += 1

        return tokens[:target_tokens]

    def generate_questions(self) -> List[BenchmarkQuestion]:
        facts = self._deep_facts()
        questions = [bq for (_s, bq) in facts]

        for base in list(questions):
            if base.category != "fact":
                continue
            questions.append(
                BenchmarkQuestion(
                    question=f"In the document, what is the exact AnswerKey for: {base.question}",
                    expected_keyword=base.expected_keyword,
                    category="paraphrase",
                )
            )

        seen = set()
        deduped: List[BenchmarkQuestion] = []
        for q in questions:
            if q.question in seen:
                continue
            seen.add(q.question)
            deduped.append(q)
        return deduped

    # ------------------------------------------------------------------ #
    #  Helpers                                                             #
    # ------------------------------------------------------------------ #

    def _accuracy(self, correct: int, total: int) -> float:
        return (correct / total) if total > 0 else 0.0

    def _context_hit(self, context_tokens: List[str], expected_keyword: str) -> bool:
        return expected_keyword.lower() in " ".join(context_tokens).lower()

    def _normalize_rows(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != 2 or x.shape[0] == 0:
            return x
        return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)

    def _cache_path_for_embeddings(self, depth: int, doc_tokens: List[str]) -> str:
        model_key = str(getattr(config, "EMBEDDING_MODEL", "embedder")).replace("/", "_").replace("\\", "_")
        return os.path.join(EMBEDDINGS_CACHE_DIR, f"depth_{depth}_len_{len(doc_tokens)}_{model_key}.npy")

    def _summarize_by_category(
        self,
        questions: List[BenchmarkQuestion],
        per_question: List[Tuple[BenchmarkQuestion, bool, bool]],
    ) -> Dict:
        by_cat: Dict[str, Dict] = {}
        for cat in sorted(set(q.category for q in questions)):
            cat_items = [(q, ok, hit) for (q, ok, hit) in per_question if q.category == cat]
            total = len(cat_items)
            if total == 0:
                continue
            by_cat[cat] = {
                "total": total,
                "accuracy": self._accuracy(sum(1 for (_, ok, _) in cat_items if ok), total),
                "context_hit_rate": self._accuracy(sum(1 for (_, _, hit) in cat_items if hit), total),
            }
        return by_cat

    def _get_embeddings(self, depth: int, doc_tokens: List[str]) -> np.ndarray:
        """Load cached embeddings or compute + cache them."""
        cache_path = self._cache_path_for_embeddings(depth, doc_tokens)
        if os.path.exists(cache_path):
            print(f"  [cache] Loading embeddings for depth {depth}...", flush=True)
            return np.load(cache_path)
        print(f"  [embed] Computing embeddings for depth {depth} ({len(doc_tokens)} tokens)...", flush=True)
        embeddings = np.asarray(
            self.inference.embedder.encode(
                doc_tokens,
                show_progress_bar=True,
                batch_size=int(getattr(config, "BENCHMARK_EMBED_BATCH_SIZE", 256)),
            ),
            dtype=np.float32,
        )
        np.save(cache_path, embeddings)
        return embeddings

    def _get_query_embeddings(self, questions: List[BenchmarkQuestion]) -> np.ndarray:
        texts = [q.question for q in questions]
        q_embs = np.asarray(
            self.inference.embedder.encode(
                texts,
                show_progress_bar=False,
                batch_size=int(getattr(config, "BENCHMARK_QUERY_EMBED_BATCH_SIZE", 64)),
            ),
            dtype=np.float32,
        )
        return self._normalize_rows(q_embs)

    def _compute_window_cache(
        self,
        doc_tokens: List[str],
        token_embeddings: np.ndarray,
        window_tokens: int,
        stride_tokens: int,
    ) -> Tuple[List[int], np.ndarray]:
        if len(doc_tokens) == 0:
            return ([], np.zeros((0, 0), dtype=np.float32))

        starts = list(range(0, max(1, len(doc_tokens) - window_tokens + 1), stride_tokens))
        last = max(0, len(doc_tokens) - window_tokens)
        if starts and starts[-1] != last:
            starts.append(last)
        if not starts:
            starts = [0]

        window_embs = []
        for s in starts:
            e = min(len(doc_tokens), s + window_tokens)
            window_embs.append(token_embeddings[s:e].mean(axis=0))
        window_embs = self._normalize_rows(np.asarray(window_embs, dtype=np.float32))
        return starts, window_embs

    def _compute_chunk_cache(
        self,
        doc_tokens: List[str],
        token_embeddings: np.ndarray,
        chunk_tokens: int,
    ) -> Tuple[List[int], np.ndarray]:
        if len(doc_tokens) == 0:
            return ([], np.zeros((0, 0), dtype=np.float32))

        chunk_starts = list(range(0, len(doc_tokens), chunk_tokens))
        chunk_embs = []
        for s in chunk_starts:
            e = min(len(doc_tokens), s + chunk_tokens)
            chunk_embs.append(token_embeddings[s:e].mean(axis=0))
        chunk_embs = self._normalize_rows(np.asarray(chunk_embs, dtype=np.float32))
        return chunk_starts, chunk_embs

    def _print_depth_summary(self, depth: int, depth_results: Dict) -> None:
        print(f"\n{'='*60}")
        print(f"  DEPTH {depth:,} tokens — RESULTS")
        print(f"{'='*60}")
        print(f"  {'Method':<22} {'Accuracy':>10} {'Hit Rate':>10} {'Latency':>10}")
        print(f"  {'-'*54}")
        for method in ("naive_truncation", "sliding_window", "basic_rag", "graph_memory"):
            r = depth_results[method]
            print(
                f"  {method:<22} {r['accuracy']*100:>9.1f}% {r['context_hit_rate']*100:>9.1f}% {r['avg_latency']:>9.2f}s"
            )
        gm = depth_results["graph_memory"]
        nt = depth_results["naive_truncation"]
        delta = (gm["accuracy"] - nt["accuracy"]) * 100
        print(f"\n  Graph vs Naive delta: {delta:+.1f}%")
        if "graph_stats" in gm:
            gs = gm["graph_stats"]
            print(f"  Clusters: {gs.get('total_clusters', '?')}  |  Active sectors: {gs.get('active_sectors', '?')}")
        print(f"{'='*60}\n", flush=True)

    # ------------------------------------------------------------------ #
    #  Checkpoint helpers                                                  #
    # ------------------------------------------------------------------ #

    def _load_checkpoint(self) -> Dict:
        if os.path.exists(CHECKPOINT_FILE):
            with open(CHECKPOINT_FILE) as f:
                data = json.load(f)
            completed = list(data.get("completed_depths", {}).keys())
            print(f"[checkpoint] Resuming — already completed depths: {completed}", flush=True)
            return data
        return {"completed_depths": {}, "curve_rows": []}

    def _save_checkpoint(self, checkpoint: Dict) -> None:
        with open(CHECKPOINT_FILE, "w") as f:
            json.dump(checkpoint, f, indent=2)

    # ------------------------------------------------------------------ #
    #  Baseline methods                                                    #
    # ------------------------------------------------------------------ #

    def run_naive_truncation(
        self,
        doc_tokens: List[str],
        questions: List[BenchmarkQuestion],
        max_context_tokens: int = config.BENCHMARK_CONTEXT_TOKENS,
    ) -> Dict:
        context_tokens = doc_tokens[:max_context_tokens]
        question_texts = [q.question for q in questions]
        contexts = [context_tokens] * len(questions)

        start = time.time()
        answers = self.inference.backbone.answer_questions_batch(
            question_texts,
            contexts,
            batch_size=int(getattr(config, "BENCHMARK_LLM_BATCH_SIZE", 8)),
        )
        total_time = time.time() - start

        per_question = []
        correct = 0
        context_hits = 0
        for q, answer in zip(questions, answers):
            llm_ok = q.expected_keyword.lower() in answer.lower()
            # Context hit for naive is per question (keyword-specific).
            this_hit = self._context_hit(context_tokens, q.expected_keyword)
            correct += int(llm_ok)
            context_hits += int(this_hit)
            per_question.append((q, llm_ok, this_hit))

        return {
            "correct": correct,
            "total": len(questions),
            "accuracy": self._accuracy(correct, len(questions)),
            "context_hit_rate": self._accuracy(context_hits, len(questions)),
            "avg_latency": total_time / len(questions) if questions else 0.0,
            "by_category": self._summarize_by_category(questions, per_question),
        }

    def run_sliding_window(
        self,
        doc_tokens: List[str],
        token_embeddings: np.ndarray,
        questions: List[BenchmarkQuestion],
        query_embs: Optional[np.ndarray] = None,
        window_starts: Optional[List[int]] = None,
        window_embs: Optional[np.ndarray] = None,
        window_tokens: int = config.BENCHMARK_WINDOW_TOKENS,
        stride_tokens: int = config.BENCHMARK_WINDOW_STRIDE_TOKENS,
    ) -> Dict:
        if len(doc_tokens) == 0:
            return {"correct": 0, "total": len(questions), "accuracy": 0.0, "context_hit_rate": 0.0, "avg_latency": 0.0, "by_category": {}}

        if query_embs is None:
            query_embs = self._get_query_embeddings(questions)
        if window_starts is None or window_embs is None:
            window_starts, window_embs = self._compute_window_cache(
                doc_tokens,
                token_embeddings,
                window_tokens=int(window_tokens),
                stride_tokens=int(stride_tokens),
            )

        sims = window_embs @ query_embs.T  # (n_windows, n_q)
        best = np.asarray(np.argmax(sims, axis=0), dtype=int)

        contexts: List[List[str]] = []
        for best_idx in best.tolist():
            s = window_starts[best_idx]
            contexts.append(doc_tokens[s: s + int(window_tokens)])

        question_texts = [q.question for q in questions]
        start = time.time()
        answers = self.inference.backbone.answer_questions_batch(
            question_texts,
            contexts,
            batch_size=int(getattr(config, "BENCHMARK_LLM_BATCH_SIZE", 8)),
        )
        total_time = time.time() - start

        per_question = []
        correct = 0
        context_hits = 0
        for q, ctx, answer in zip(questions, contexts, answers):
            llm_ok = q.expected_keyword.lower() in answer.lower()
            hit = self._context_hit(ctx, q.expected_keyword)
            correct += int(llm_ok)
            context_hits += int(hit)
            per_question.append((q, llm_ok, hit))

        return {
            "correct": correct,
            "total": len(questions),
            "accuracy": self._accuracy(correct, len(questions)),
            "context_hit_rate": self._accuracy(context_hits, len(questions)),
            "avg_latency": total_time / len(questions) if questions else 0.0,
            "by_category": self._summarize_by_category(questions, per_question),
        }

    def run_basic_rag(
        self,
        doc_tokens: List[str],
        token_embeddings: np.ndarray,
        questions: List[BenchmarkQuestion],
        query_embs: Optional[np.ndarray] = None,
        chunk_starts: Optional[List[int]] = None,
        chunk_embs: Optional[np.ndarray] = None,
        chunk_sims: Optional[np.ndarray] = None,
        chunk_tokens: int = config.BENCHMARK_RAG_CHUNK_TOKENS,
        top_k: int = config.BENCHMARK_RAG_TOP_K,
        max_context_tokens: int = config.BENCHMARK_CONTEXT_TOKENS,
    ) -> Dict:
        if len(doc_tokens) == 0:
            return {"correct": 0, "total": len(questions), "accuracy": 0.0, "context_hit_rate": 0.0, "avg_latency": 0.0, "by_category": {}}

        if query_embs is None:
            query_embs = self._get_query_embeddings(questions)
        if chunk_starts is None or chunk_embs is None:
            chunk_starts, chunk_embs = self._compute_chunk_cache(
                doc_tokens,
                token_embeddings,
                chunk_tokens=int(chunk_tokens),
            )
        if chunk_sims is None:
            chunk_sims = chunk_embs @ query_embs.T  # (n_chunks, n_q)

        contexts: List[List[str]] = []
        n_chunks = int(chunk_sims.shape[0])
        k = min(int(top_k), n_chunks) if n_chunks > 0 else 0

        for qi in range(len(questions)):
            sims_col = chunk_sims[:, qi]
            if k <= 0:
                contexts.append([])
                continue

            top = np.argpartition(-sims_col, kth=k - 1)[:k]
            top = top[np.argsort(-sims_col[top])]

            ctx: List[str] = []
            for idx in top.tolist():
                s = chunk_starts[int(idx)]
                ctx.extend(doc_tokens[s: s + int(chunk_tokens)])
                if len(ctx) >= max_context_tokens:
                    break
            contexts.append(ctx[:max_context_tokens])

        question_texts = [q.question for q in questions]
        start = time.time()
        answers = self.inference.backbone.answer_questions_batch(
            question_texts,
            contexts,
            batch_size=int(getattr(config, "BENCHMARK_LLM_BATCH_SIZE", 8)),
        )
        total_time = time.time() - start

        per_question = []
        correct = 0
        context_hits = 0
        for q, ctx, answer in zip(questions, contexts, answers):
            llm_ok = q.expected_keyword.lower() in answer.lower()
            hit = self._context_hit(ctx, q.expected_keyword)
            correct += int(llm_ok)
            context_hits += int(hit)
            per_question.append((q, llm_ok, hit))

        return {
            "correct": correct,
            "total": len(questions),
            "accuracy": self._accuracy(correct, len(questions)),
            "context_hit_rate": self._accuracy(context_hits, len(questions)),
            "avg_latency": total_time / len(questions) if questions else 0.0,
            "by_category": self._summarize_by_category(questions, per_question),
        }

    def run_graph_memory(
        self,
        doc_tokens: List[str],
        token_embeddings: np.ndarray,
        questions: List[BenchmarkQuestion],
        query_embs: Optional[np.ndarray] = None,
        chunk_starts: Optional[List[int]] = None,
        chunk_sims: Optional[np.ndarray] = None,
        chunk_tokens: int = config.BENCHMARK_RAG_CHUNK_TOKENS,
        chunk_size: int = 100,
        max_context_tokens: int = config.BENCHMARK_CONTEXT_TOKENS,
    ) -> Dict:
        if query_embs is None:
            query_embs = self._get_query_embeddings(questions)

        # Keep models loaded; reset only runtime graph state.
        self.inference.reset_memory()
        self.inference.ingest_tokens_with_embeddings(doc_tokens, token_embeddings, chunk_size=chunk_size)

        if chunk_starts is None:
            chunk_starts = list(range(0, len(doc_tokens), int(chunk_tokens)))
        if chunk_sims is None:
            _chunk_starts, chunk_embs = self._compute_chunk_cache(doc_tokens, token_embeddings, chunk_tokens=int(chunk_tokens))
            chunk_starts = chunk_starts or _chunk_starts
            chunk_sims = chunk_embs @ query_embs.T

        def fallback_rag_for_question(qi: int, top_k: int = config.BENCHMARK_RAG_TOP_K) -> List[str]:
            sims_col = chunk_sims[:, qi]
            n_chunks = int(sims_col.shape[0])
            k = min(int(top_k), n_chunks) if n_chunks > 0 else 0
            if k <= 0:
                return []
            top = np.argpartition(-sims_col, kth=k - 1)[:k]
            top = top[np.argsort(-sims_col[top])]
            ctx: List[str] = []
            for idx in top.tolist():
                s = chunk_starts[int(idx)]
                ctx.extend(doc_tokens[s: s + int(chunk_tokens)])
                if len(ctx) >= max_context_tokens:
                    break
            return ctx[:max_context_tokens]

        contexts_for_hit: List[List[str]] = []
        contexts_for_llm: List[List[str]] = []

        vanilla = self.inference.graduator.get_vanilla_window()

        for qi, q in enumerate(questions):
            query_embedding = query_embs[qi]

            graph_tokens = self.inference.retriever.retrieve_with_traversal(
                query_embedding,
                max_tokens=int(getattr(config, "BENCHMARK_GRAPH_MAX_TOKENS", 1200)),
                max_hops=int(getattr(config, "BENCHMARK_GRAPH_MAX_HOPS", 2)),
            )

            if not graph_tokens or len(graph_tokens) < 50:
                graph_tokens = fallback_rag_for_question(qi)

            context = graph_tokens[:max_context_tokens] if graph_tokens else []
            context_tokens = (context + vanilla)[-max_context_tokens:]

            contexts_for_hit.append(context)
            contexts_for_llm.append(context_tokens)

        question_texts = [q.question for q in questions]
        start = time.time()
        answers = self.inference.backbone.answer_questions_batch(
            question_texts,
            contexts_for_llm,
            batch_size=int(getattr(config, "BENCHMARK_LLM_BATCH_SIZE", 8)),
        )
        total_time = time.time() - start

        correct = 0
        context_hits = 0
        per_question = []
        for q, ctx_hit, answer in zip(questions, contexts_for_hit, answers):
            llm_ok = q.expected_keyword.lower() in answer.lower()
            hit = self._context_hit(ctx_hit, q.expected_keyword)
            correct += int(llm_ok)
            context_hits += int(hit)
            per_question.append((q, llm_ok, hit))

        stats = self.inference.get_stats()

        return {
            "correct": correct,
            "total": len(questions),
            "accuracy": self._accuracy(correct, len(questions)),
            "context_hit_rate": self._accuracy(context_hits, len(questions)),
            "avg_latency": total_time / len(questions) if questions else 0.0,
            "graph_stats": stats,
            "by_category": self._summarize_by_category(questions, per_question),
        }

    # ------------------------------------------------------------------ #
    #  Depth sweep                                                         #
    # ------------------------------------------------------------------ #

    def run_depth_sweep(
        self,
        depths: List[int],
        tail_tokens: int = 20000,
        questions: Optional[List[BenchmarkQuestion]] = None,
        inject_contradictions: bool = False,
    ) -> Dict:
        if questions is None:
            questions = self.generate_questions()

        max_q = int(getattr(config, "BENCHMARK_MAX_QUESTIONS", 0) or 0)
        if max_q > 0 and len(questions) > max_q:
            questions = questions[:max_q]

        query_embs = self._get_query_embeddings(questions)

        checkpoint = self._load_checkpoint()
        sweep = checkpoint["completed_depths"]
        curve_rows = checkpoint["curve_rows"]

        for depth in depths:
            if str(depth) in sweep:
                print(f"[checkpoint] Skipping depth {depth:,} — already done.", flush=True)
                continue

            print(f"\n>>> Starting depth {depth:,} tokens...", flush=True)
            t0 = time.time()

            target_tokens = depth + tail_tokens
            doc_tokens = self.generate_test_tokens(
                target_tokens=target_tokens,
                facts_at_token=depth,
                tail_tokens=tail_tokens,
                inject_contradictions=inject_contradictions,
            )

            token_embeddings = self._get_embeddings(depth, doc_tokens)

            window_starts, window_embs = self._compute_window_cache(
                doc_tokens,
                token_embeddings,
                window_tokens=int(getattr(config, "BENCHMARK_WINDOW_TOKENS", 800)),
                stride_tokens=int(getattr(config, "BENCHMARK_WINDOW_STRIDE_TOKENS", 2000)),
            )

            chunk_starts, chunk_embs = self._compute_chunk_cache(
                doc_tokens,
                token_embeddings,
                chunk_tokens=int(getattr(config, "BENCHMARK_RAG_CHUNK_TOKENS", 200)),
            )
            chunk_sims = chunk_embs @ query_embs.T if chunk_embs.size else np.zeros((0, len(questions)), dtype=np.float32)

            print(f"  Running naive_truncation...", flush=True)
            nt = self.run_naive_truncation(doc_tokens, questions)

            print(f"  Running sliding_window...", flush=True)
            sw = self.run_sliding_window(
                doc_tokens,
                token_embeddings,
                questions,
                query_embs=query_embs,
                window_starts=window_starts,
                window_embs=window_embs,
            )

            print(f"  Running basic_rag...", flush=True)
            br = self.run_basic_rag(
                doc_tokens,
                token_embeddings,
                questions,
                query_embs=query_embs,
                chunk_starts=chunk_starts,
                chunk_embs=chunk_embs,
                chunk_sims=chunk_sims,
            )

            print(f"  Running graph_memory...", flush=True)
            gm = self.run_graph_memory(
                doc_tokens,
                token_embeddings,
                questions,
                query_embs=query_embs,
                chunk_starts=chunk_starts,
                chunk_sims=chunk_sims,
            )

            depth_results = {
                "doc_tokens": len(doc_tokens),
                "facts_at_token": depth,
                "naive_truncation": nt,
                "sliding_window": sw,
                "basic_rag": br,
                "graph_memory": gm,
            }

            self._print_depth_summary(depth, depth_results)

            # Checkpoint after each depth
            sweep[str(depth)] = depth_results
            for method, r in [("naive_truncation", nt), ("sliding_window", sw), ("basic_rag", br), ("graph_memory", gm)]:
                curve_rows.append({
                    "depth": depth,
                    "method": method,
                    "accuracy": r["accuracy"],
                    "context_hit_rate": r["context_hit_rate"],
                    "avg_latency": r["avg_latency"],
                })
            checkpoint["completed_depths"] = sweep
            checkpoint["curve_rows"] = curve_rows
            self._save_checkpoint(checkpoint)

            elapsed = time.time() - t0
            print(f"  Depth {depth:,} completed in {elapsed/60:.1f} min", flush=True)

        # Write final CSV
        with open("benchmark_curve.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["depth", "method", "accuracy", "context_hit_rate", "avg_latency"])
            w.writeheader()
            w.writerows(curve_rows)

        print("\n[done] Results saved to benchmark_curve.csv", flush=True)
        return {"depth_sweep": sweep, "curve_csv": "benchmark_curve.csv"}

    def run_full_experiment(self) -> Dict:
        depths = list(getattr(config, "BENCHMARK_DEPTHS", [20000, 40000, 60000, 80000, 100000]))
        print(f"Depth sweep: {depths}")
        questions = self.generate_questions()
        print(f"Questions: {len(questions)}")
        return self.run_depth_sweep(
            depths=depths,
            tail_tokens=int(getattr(config, "BENCHMARK_TAIL_TOKENS", 20000)),
            questions=questions,
        )
