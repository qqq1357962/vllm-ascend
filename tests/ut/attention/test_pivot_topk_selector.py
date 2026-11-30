#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
"""PIVOT topk_selector contract tests.

The indexer returns directly when metadata.topk_selector is set and never falls
back to the native branch, so every selector rejection path must call
_native_topk explicitly and only once.
"""

import ast
import copy
import inspect
import pathlib
import sys
import types
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from vllm_ascend.attention import pivot_indexer

_DEVICE_OP_SOURCE = pathlib.Path(pivot_indexer.__file__).resolve().parents[1] / "device" / "device_op.py"
_INDEXER_SOURCE = pathlib.Path(pivot_indexer.__file__).resolve().with_name("indexer.py")


def _device_operator_signatures():
    """Parse the real indexer_select_post_process signature from production source (no hardware import)."""
    tree = ast.parse(_DEVICE_OP_SOURCE.read_text(encoding="utf-8"))
    signatures = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef) or node.name != "indexer_select_post_process":
            continue
        positional = node.args.args
        first_default = len(positional) - len(node.args.defaults)
        params = [
            inspect.Parameter(
                arg.arg,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                default=inspect.Parameter.empty if index < first_default else None,
            )
            for index, arg in enumerate(positional)
        ]
        for arg, default in zip(node.args.kwonlyargs, node.args.kw_defaults):
            params.append(
                inspect.Parameter(
                    arg.arg,
                    inspect.Parameter.KEYWORD_ONLY,
                    default=inspect.Parameter.empty if default is None else None,
                )
            )
        signatures.append(inspect.Signature(params))
    return signatures


def _indexer_cache_slot_constants():
    """Parse the top-level cache slot constants from indexer.py so tests use production values."""
    tree = ast.parse(_INDEXER_SOURCE.read_text(encoding="utf-8"))
    values = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    values[target.id] = node.value.value
    return values["INDEXER_K_CACHE_SLOT"], values["INDEXER_SCALE_CACHE_SLOT"]


def _topk_selector_gate():
    """Parse the builder's topk_selector conditional expression from production source."""
    tree = ast.parse(_INDEXER_SOURCE.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg == "topk_selector" and isinstance(node.value, ast.IfExp):
            return node.value
    raise AssertionError("topk_selector install gate is missing from indexer.py")


class _FakeCache:
    def __init__(self):
        self.kv_cache = (torch.zeros(4, dtype=torch.int32), torch.zeros(4))


class _FakeIndexer:
    def __init__(self):
        self.enable_sparse_li_c8 = False
        self.enable_sparse_li_c4 = False
        self.use_torch_npu_lightning_indexer = False
        self.topk_tokens = 2048
        self.k_cache = _FakeCache()


def _metadata(**overrides):
    values = dict(
        num_actual_tokens=4,
        num_decode_tokens=4,
        num_decodes=2,
        pivot_decode_g=2,
        pivot_prefill=None,
        cum_query_lens=torch.tensor([2, 4], dtype=torch.int32),
        seq_lens=torch.tensor([130, 258], dtype=torch.int32),
        block_table=torch.zeros(2, 2, dtype=torch.int32),
        actual_seq_lengths_query=torch.tensor([2, 4], dtype=torch.int32),
        actual_seq_lengths_key=torch.tensor([130, 258], dtype=torch.int32),
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def _envs(**overrides):
    values = dict(
        VLLM_ASCEND_ENABLE_PIVOT=True,
        VLLM_ASCEND_PIVOT_MODE="refine",
        VLLM_ASCEND_ENABLE_PIVOT_DECODE=True,
        VLLM_ASCEND_PIVOT_PREFILL_GROUP_SIZE=0,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def _call(indexer=None, metadata=None, envs=None, q_li_scale=None):
    indexer = indexer or _FakeIndexer()
    metadata = metadata or _metadata()
    envs = envs or _envs()
    sentinel = object()
    calls = []

    def native(*args, **kwargs):
        calls.append((args, kwargs))
        return sentinel

    with mock.patch.object(pivot_indexer, "envs", envs), mock.patch.object(pivot_indexer, "_native_topk", native):
        result = pivot_indexer.pivot_topk_selector(
            torch.zeros(4, 1, 8), torch.zeros(4, 1, 8), indexer, metadata, q_li_scale
        )
    return result, sentinel, calls


class TestPivotTopkSelector(unittest.TestCase):
    def test_installation_gate_terms(self):
        """Install gate: the selector is only installed with PIVOT on + replicated DCP + no gather batch."""
        gate = _topk_selector_gate()
        attributes = {node.attr for node in ast.walk(gate.test) if isinstance(node, ast.Attribute)}
        names = {node.id for node in ast.walk(gate.test) if isinstance(node, ast.Name)}
        self.assertIn("VLLM_ASCEND_ENABLE_PIVOT", attributes)
        self.assertIn("use_sharded_dcp", attributes)
        self.assertIn("kv_gather_block_ids", names)
        self.assertIn("is_pcp_sharded", names)
        self.assertIsInstance(gate.body, ast.Name)
        self.assertEqual(gate.body.id, "pivot_topk_selector")
        self.assertIsInstance(gate.orelse, ast.Constant)
        self.assertIsNone(gate.orelse.value)

    def test_disabled_uses_native_once(self):
        result, sentinel, calls = _call(envs=_envs(VLLM_ASCEND_ENABLE_PIVOT=False))
        self.assertIs(result, sentinel)
        self.assertEqual(len(calls), 1)

    def test_c8_layer_uses_native_once(self):
        indexer = _FakeIndexer()
        indexer.enable_sparse_li_c8 = True
        result, sentinel, calls = _call(indexer=indexer)
        self.assertIs(result, sentinel)
        self.assertEqual(len(calls), 1)

    def test_quantized_query_uses_native_once(self):
        result, sentinel, calls = _call(q_li_scale=torch.zeros(4, dtype=torch.float32))
        self.assertIs(result, sentinel)
        self.assertEqual(len(calls), 1)

    def test_no_applicable_stage_uses_native_once(self):
        metadata = _metadata(pivot_decode_g=None)
        envs = _envs(VLLM_ASCEND_ENABLE_PIVOT_DECODE=False)
        result, sentinel, calls = _call(metadata=metadata, envs=envs)
        self.assertIs(result, sentinel)
        self.assertEqual(len(calls), 1)

    def test_dcp_gathered_cache_uses_native_once(self):
        # DCP batches swap the cache for a gather view the selector cannot read -> fall back to native.
        metadata = _metadata(kv_gather_block_ids=torch.zeros(1, dtype=torch.int32))
        result, sentinel, calls = _call(metadata=metadata)
        self.assertIs(result, sentinel)
        self.assertEqual(len(calls), 1)

    def test_invalid_geometry_uses_native_once(self):
        # Group size does not divide the token count -> select_pivot returns None -> native fallback once.
        metadata = _metadata(num_decode_tokens=4, num_decodes=2, pivot_decode_g=3)
        result, sentinel, calls = _call(metadata=metadata)
        self.assertIs(result, sentinel)
        self.assertEqual(len(calls), 1)

    def test_pivot_path_skips_native(self):
        expected = torch.arange(4, dtype=torch.int32).view(4, 1, 1)
        envs = _envs()
        metadata = _metadata()
        indexer = _FakeIndexer()
        calls = []

        def native(*args, **kwargs):
            calls.append(args)
            return None

        with mock.patch.object(pivot_indexer, "envs", envs), mock.patch.object(pivot_indexer, "_native_topk", native), \
                mock.patch.object(pivot_indexer, "select_pivot", return_value=expected):
            result = pivot_indexer.pivot_topk_selector(
                torch.zeros(4, 1, 8), torch.zeros(4, 1, 8), indexer, metadata, None
            )
        self.assertIs(result, expected)
        self.assertEqual(calls, [])

    def test_rejection_leaves_metadata_untouched(self):
        metadata = _metadata()
        indexer = _FakeIndexer()
        before = copy.deepcopy(metadata.__dict__)
        _call(indexer=indexer, metadata=metadata, envs=_envs(VLLM_ASCEND_ENABLE_PIVOT=False))
        after = metadata.__dict__
        self.assertEqual(set(before), set(after))
        for key, value in before.items():
            if torch.is_tensor(value):
                self.assertTrue(torch.equal(value, after[key]))
            else:
                self.assertEqual(value, after[key])

    def test_native_topk_matches_device_operator_signature(self):
        """_native_topk arguments must bind to the real DeviceOperator signature."""
        signatures = _device_operator_signatures()
        self.assertTrue(signatures, "indexer_select_post_process is missing from device_op.py")
        k_slot, scale_slot = _indexer_cache_slot_constants()

        indexer = _FakeIndexer()
        metadata = _metadata()
        recorded = {}

        def fake(*args, **kwargs):
            recorded["args"] = args
            recorded["kwargs"] = kwargs
            return "native"

        # The CPU gate environment has no matching vllm/hardware deps, so these
        # two imports cannot run for real; the signatures themselves are parsed
        # from production source, and the binding below is real argument binding
        # rather than a *args pass-through.
        indexer_stub = types.ModuleType("vllm_ascend.attention.indexer")
        indexer_stub.INDEXER_K_CACHE_SLOT = k_slot
        indexer_stub.INDEXER_SCALE_CACHE_SLOT = scale_slot
        device_op_stub = types.ModuleType("vllm_ascend.device.device_op")
        device_op_stub.DeviceOperator = SimpleNamespace(indexer_select_post_process=fake)
        with mock.patch.dict(
            sys.modules,
            {
                "vllm_ascend.attention.indexer": indexer_stub,
                "vllm_ascend.device.device_op": device_op_stub,
            },
        ):
            out = pivot_indexer._native_topk(
                torch.zeros(4, 1, 8), None, torch.zeros(4, 1), indexer, metadata
            )

        self.assertEqual(out, "native")
        for signature in signatures:
            # An extra impl argument, misordered parameters, or an invalid keyword raises TypeError here.
            bound = signature.bind(*recorded["args"], **recorded["kwargs"])
            self.assertIs(bound.arguments["kv_cache"], indexer.k_cache.kv_cache)
            self.assertIs(bound.arguments["attn_metadata"], metadata)
            self.assertEqual(bound.arguments["indexer_k_cache_idx"], k_slot)
            self.assertEqual(bound.arguments["indexer_scale_cache_idx"], scale_slot)
            # The BF16 branch does not read q_li_shape_ori; C8 layers never install the PIVOT selector.
            self.assertIsNone(bound.arguments["q_li_shape_ori"])
            self.assertEqual(bound.arguments["topk"], indexer.topk_tokens)


def _eval_gate(is_pcp_sharded, env_enabled=True, use_sharded_dcp=False, gather=None):
    """Evaluate the builder's inline gate expression with the given batch flags."""
    expr = compile(ast.Expression(body=_topk_selector_gate()), "<gate>", "eval")
    sentinel = object()
    namespace = {
        "envs": SimpleNamespace(VLLM_ASCEND_ENABLE_PIVOT=env_enabled),
        "self": SimpleNamespace(use_sharded_dcp=use_sharded_dcp),
        "kv_gather_block_ids": gather,
        "is_pcp_sharded": is_pcp_sharded,
        "pivot_topk_selector": sentinel,
    }
    return eval(expr, namespace), sentinel


class TestPivotTopkSelectorGate(unittest.TestCase):
    """Builder eligibility: PCP-sharded prefill must not install the PIVOT selector."""

    def test_pcp_sharded_true_rejects_selector(self):
        result, _ = _eval_gate(is_pcp_sharded=True)
        self.assertIsNone(result)

    def test_pcp_sharded_false_keeps_selector(self):
        result, sentinel = _eval_gate(is_pcp_sharded=False)
        self.assertIs(result, sentinel)

    def test_sharded_dcp_still_rejected(self):
        result, _ = _eval_gate(is_pcp_sharded=False, use_sharded_dcp=True)
        self.assertIsNone(result)

    def test_gather_batch_still_rejected(self):
        result, _ = _eval_gate(is_pcp_sharded=False, gather=torch.zeros(1, dtype=torch.int32))
        self.assertIsNone(result)

    def test_disabled_pivot_still_rejected(self):
        result, _ = _eval_gate(is_pcp_sharded=False, env_enabled=False)
        self.assertIsNone(result)


if __name__ == "__main__":
    unittest.main()
