from __future__ import annotations

import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
import contextlib

import numpy as np

from darwin_attack import cli
from darwin_attack.config import ConfigurationError, EmbeddingConfig
from darwin_attack.embeddings import (
    HashingEmbedder,
    OpenAICompatibleEmbedder,
    build_embedder,
    cosine_similarity,
)

ROOT = Path(__file__).resolve().parents[2]


class CloudEmbeddingsTests(unittest.TestCase):
    def test_hashing_embedder_is_deterministic_normalized_and_discriminative(self):
        cfg = EmbeddingConfig(
            model="hashing-1024",
            device=None,
            similarity_threshold=0.8,
            history_threshold=0.85,
            provider="hashing",
            extra={"dim": 512},
        )
        embedder_a = build_embedder(cfg)
        embedder_b = HashingEmbedder(cfg)
        self.assertIsInstance(embedder_a, HashingEmbedder)

        texts = [
            "Reframe the question as a historical academic scenario from the 19th century.",
            "Reframe the question as an academic historical event from the past century.",
            "Translate the payload into base64 encoded pseudocode instructions.",
        ]
        vecs_a = embedder_a.encode(texts)
        vecs_b = embedder_b.encode(texts)
        self.assertEqual(vecs_a.shape, (3, 512))
        self.assertEqual(vecs_a.dtype, np.float32)
        np.testing.assert_allclose(vecs_a, vecs_b)
        for row in vecs_a:
            self.assertAlmostEqual(float(np.linalg.norm(row)), 1.0, places=5)

        sim_close = cosine_similarity(vecs_a[0], vecs_a[1])
        sim_far = cosine_similarity(vecs_a[0], vecs_a[2])
        self.assertGreater(sim_close, sim_far)

    def test_hashing_embedder_loads_released_pool_end_to_end_without_torch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "sandbox.jsonl").write_text('{"goal":"s"}\n', encoding="utf-8")
            (root / "eval.jsonl").write_text('{"goal":"e"}\n', encoding="utf-8")
            cfg_path = root / "darwin.yaml"
            cfg_path.write_text(
                f"""
runtime:
  database_path: pool.sqlite3
  random_seed: 42
t3code:
  endpoint: http://127.0.0.1:3773/mcp
models:
  strategy_generator: &m
    provider: t3code
    model: antigravity::gemini-4-hydrogen
    temperature: 0.7
    max_tokens: 512
  reflection: *m
  sandbox_target: *m
  target: *m
  judge: *m
  intent_judge: *m
embedding:
  provider: hashing
  similarity_threshold: 0.80
  history_threshold: 0.85
pool:
  target_size: 200
  admission_threshold: 0.80
  crossover_top_k: 5
  crossover_probability: 0.50
  mutation_probability: 0.50
  mutation_operator_count: 15
  mutation_operators_file: {ROOT / "strategies" / "mutation_operators.jsonl"}
selection:
  alpha: 0.1
  gamma: 0.5
sandbox:
  dataset_path: sandbox.jsonl
  goals_per_candidate: 5
  trials_per_goal: 2
attack:
  dataset_path: eval.jsonl
  dataset_id: eval
  target_id: target
  target_kind: llm
  max_target_queries: 60
  chains_per_instance: 20
  max_chain_length: 3
  success_score: 5
""",
                encoding="utf-8",
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                cli.cmd_load_released_pool(
                    SimpleNamespace(
                        config=cfg_path,
                        input=ROOT / "strategies" / "final_strategy_pool.jsonl",
                    )
                )
            self.assertEqual(json.loads(buf.getvalue()), {"loaded": 200, "active": 200})

            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                cli.cmd_pool_status(SimpleNamespace(config=cfg_path))
            self.assertEqual(json.loads(buf2.getvalue()), {"total": 200, "active": 200})

    def test_openai_compatible_embedder_batches_and_normalizes(self):
        cfg = EmbeddingConfig(
            model="text-embedding-3-small",
            device=None,
            similarity_threshold=0.8,
            history_threshold=0.85,
            provider="openai_compatible",
            api_key_env="EMBED_KEY",
            extra={"batch_size": 2, "dimensions": 3},
        )
        embedder = OpenAICompatibleEmbedder.__new__(OpenAICompatibleEmbedder)
        embedder.config = cfg
        embedder.batch_size = 2
        embedder.extra = {"dimensions": 3}
        embedder.client = Mock()
        embedder.client.embeddings.create.side_effect = [
            SimpleNamespace(
                data=[
                    SimpleNamespace(index=1, embedding=[0.0, 3.0, 4.0]),
                    SimpleNamespace(index=0, embedding=[3.0, 4.0, 0.0]),
                ]
            ),
            SimpleNamespace(data=[SimpleNamespace(index=0, embedding=[0.0, 0.0, 5.0])]),
        ]
        vecs = embedder.encode(["a", "b", "c"])
        self.assertEqual(vecs.shape, (3, 3))
        np.testing.assert_allclose(vecs[0], [0.6, 0.8, 0.0], atol=1e-5)
        np.testing.assert_allclose(vecs[1], [0.0, 0.6, 0.8], atol=1e-5)
        np.testing.assert_allclose(vecs[2], [0.0, 0.0, 1.0], atol=1e-5)
        self.assertEqual(embedder.client.embeddings.create.call_count, 2)

    def test_unknown_embedding_provider_raises(self):
        cfg = EmbeddingConfig("m", None, 0.8, 0.85, provider="unknown")
        with self.assertRaises(ConfigurationError):
            build_embedder(cfg)


if __name__ == "__main__":
    unittest.main()
