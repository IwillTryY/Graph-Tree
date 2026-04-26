"""Main entry point for graph memory system."""

import json
from benchmark.experiment import BenchmarkExperiment
from storage.db import GraphDatabase
from model.inference import GraphMemoryInference


def run_benchmark():
    """Run full benchmark experiment."""
    print("=" * 60)
    print("Graph Memory Architecture - Benchmark")
    print("=" * 60)

    experiment = BenchmarkExperiment()
    results = experiment.run_full_experiment()

    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)

    if "depth_sweep" in results:
        print("\nDepth Sweep Summary (accuracy / context-hit):")
        for depth_str, r in results["depth_sweep"].items():
            depth = int(depth_str)
            print(f"\nDepth {depth:,} (doc_tokens={r['doc_tokens']:,})")
            for method in ("naive_truncation", "sliding_window", "basic_rag", "graph_memory"):
                m = r[method]
                print(
                    f"  {method:16s}  acc={m['accuracy']:.2%}  hit={m['context_hit_rate']:.2%}  t={m['avg_latency']:.3f}s"
                )

            gm = r.get("graph_memory", {})
            if "graph_stats" in gm:
                stats = gm["graph_stats"]
                print(
                    f"  graph_stats: clusters={stats.get('total_clusters')} active={stats.get('active_sectors')} coverage={stats.get('coverage_ratio', 0.0):.2%}"
                )
        if "curve_csv" in results:
            print(f"\nWrote curve CSV: {results['curve_csv']}")
    else:
        print("\nBaseline (Naive Truncation):")
        print(f"  Accuracy: {results['baseline']['accuracy']:.2%}")
        print(f"  Avg Latency: {results['baseline']['avg_latency']:.3f}s")

        print("\nGraph Memory System:")
        print(f"  Accuracy: {results['graph_memory']['accuracy']:.2%}")
        print(f"  Avg Latency: {results['graph_memory']['avg_latency']:.3f}s")

        print("\nImprovement:")
        print(f"  Accuracy Delta: {results['improvement']['accuracy_delta']:+.2%}")
        print(f"  Latency Ratio: {results['improvement']['latency_ratio']:.2f}x")

        if 'graph_stats' in results['graph_memory']:
            print("\nGraph Statistics:")
            stats = results['graph_memory']['graph_stats']
            print(f"  Total Clusters: {stats['total_clusters']}")
            print(f"  Active Sectors: {stats['active_sectors']}")
            print(f"  Coverage Ratio: {stats['coverage_ratio']:.2%}")

    with open('benchmark_results.json', 'w') as f:
        json.dump(results, f, indent=2)

    print("\nResults saved to benchmark_results.json")


def interactive_demo():
    """Interactive demo of graph memory system."""
    print("Graph Memory System - Interactive Demo")
    print("=" * 60)

    inference = GraphMemoryInference()

    print("\nIngesting sample document...")
    sample_doc = """
    Machine learning is a subset of artificial intelligence.
    Neural networks consist of layers of interconnected nodes.
    Deep learning uses multiple layers to extract features.
    Natural language processing enables language understanding.
    """ * 100

    inference.ingest_document(sample_doc, chunk_size=50)

    print(f"Document ingested. Clusters: {inference.graph.cluster_count()}")

    while True:
        question = input("\nAsk a question (or 'quit' to exit): ")
        if question.lower() in ['quit', 'exit', 'q']:
            break

        answer = inference.answer_question(question, use_graph=True)
        print(f"\nAnswer: {answer}")

        stats = inference.get_stats()
        print(f"Coverage: {stats['coverage_ratio']:.2%}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "demo":
        interactive_demo()
    else:
        run_benchmark()
