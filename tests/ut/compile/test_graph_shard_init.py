# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Storage-free logical FSDP inputs and local graph initialization."""

import unittest
from unittest.mock import MagicMock, Mock, patch

import torch
from torch import nn

from hyper_parallel.compile.graph_shard_init import shard_initialization_context, shard_meta_parameters
from hyper_parallel.compile.tracer.graph_tracer import trace_model_graph


class TestGraphShardInit(unittest.TestCase):
    """Validate shape, padding and fake logical metadata without device storage."""

    def test_fully_sharded_embedding_init_keeps_the_logical_trace_shape(self) -> None:
        """Capture a padded full embedding but only initialize local rows."""
        model = nn.Embedding(11, 4, padding_idx=7, device="meta")
        mesh = MagicMock(mesh_dim_names=("dp_shard",), ndim=1)
        mesh["dp_shard"].rank_list = (0, 1)
        mesh.size.return_value = 2
        mesh.get_local_rank.return_value = 1
        manager = Mock()
        manager.parameter_mesh_bindings.return_value = {model.weight: mesh}
        with patch("hyper_parallel.compile.graph_shard_init.FSDPMeshInfo"), \
             patch("hyper_parallel.compile.graph_shard_init._eager_init_layout") as layout:
            layout.return_value.tensor_shape = (11, 4)
            shard_meta_parameters(model, manager, {})
        self.assertEqual(model.weight.shape, (6, 4))
        model.to_empty(device="cpu")
        physical = model.weight
        with patch("hyper_parallel.compile.graph_shard_init.DTensor.from_local_with_layout",
                   side_effect=lambda local, _layout, *, shape: local) as wrap:
            with shard_initialization_context(model):
                self.assertEqual(model.weight.shape, (5, 4))
                self.assertEqual(model.padding_idx, 7)
                nn.init.ones_(model.weight)
        self.assertEqual(wrap.call_args.kwargs["shape"], (11, 4))
        self.assertIs(model.weight, physical)
        torch.testing.assert_close(model.weight[:-1], torch.ones(5, 4), atol=0, rtol=0)
        torch.testing.assert_close(model.weight[-1], torch.zeros(4), atol=0, rtol=0)
        for dynamic in (False, True):
            with self.subTest(dynamic=dynamic):
                graph = trace_model_graph(model, lambda module, indices: module(indices).sum(),
                                          {"indices": torch.tensor([0, 7, 10])}, dynamic=dynamic)
                self.assertEqual(graph.param_shapes["weight"], (11, 4))
                self.assertEqual(graph.example_inputs[0].shape, (11, 4))
                self.assertEqual(model.weight.shape, (6, 4))
