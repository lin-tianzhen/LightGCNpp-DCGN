"""
model_ca.py -- CA-LightGCN++ (Collaboration-Aware LightGCN++)

Architecture = LightGCN++ (asymmetric degree normalisation + per-step L2
normalisation + gamma-balanced layer pooling + BPR) whose neighbour weights are
additionally modulated by the *collaboration consistency* (CIR) of every
directed edge, see cir_graph.py:

    A^ca_{t,n} = |N_t|^{-alpha} * |N_n|^{-beta} * g_t(n),
    g_t(n)      = row-rescaled power of CIR_t(n)  (row sums kept EXACTLY equal
                  to the LightGCN++ operator, so its norm-scaling law
                  ||e_t^{(k)}|| ~ |N_t|^{1-alpha} is untouched).

Everything else (embeddings, propagation, pooling, reward, regulariser, eval)
is inherited from model.LightGCN without any change, i.e. the model is a
strict superset of the LightGCN++ baseline:
    --cir_mode none   (or --cir_eta 0)  ->   exact LightGCN++ operator.
"""
import torch

import cir_graph
from model import LightGCN


class CALLightGCN(LightGCN):
    """LightGCN++ with CIR (collaboration-consistency) neighbour weighting."""

    IMPL_VERSION = 'ca-v1'

    def __init__(self, config: dict, dataset):
        super(CALLightGCN, self).__init__(config, dataset)

        self.cir_mode = str(config.get('cir_mode', 'jc'))
        self.cir_eta = float(config.get('cir_eta', 1.0))
        self.cir_clip = float(config.get('cir_clip', 4.0))

        # replace the plain LightGCN++ adjacency by the CA adjacency
        # (cached on disk, see cir_graph.build_ca_adj)
        self.Graph = cir_graph.ca_graph_tensor(dataset, config, self.Graph.device)

        print(f"[CA] IMPL={self.IMPL_VERSION} mode={self.cir_mode} "
              f"eta={self.cir_eta} clip={self.cir_clip} "
              f"graph nnz={self.Graph._nnz()} "
              f"(2*train={2 * dataset.trainDataSize})", flush=True)
        if self.cir_mode == 'none' or self.cir_eta == 0.0:
            print('[CA] CIR prior OFF -> this run is the exact LightGCN++ path',
                  flush=True)