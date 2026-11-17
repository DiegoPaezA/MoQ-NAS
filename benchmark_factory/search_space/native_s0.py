"""Native-S0 (control, frozen with its defects; nss_v1_spec.md §2): built by core.cnn.master.create_model.

The operator set is the historical one (space signature ef0157aaaec4 of the N0 inventory): 20 genes over 11
functions in natural order, as the engine lists them. Poolings that do not fit the feature map are skipped by the
native builder and the head flattens; both are part of the control and are not corrected.
"""
import copy
import re

import torch

from core.cnn.master import create_model

from .. import ids
from .base import FLOPS_COUNTER, check_genotype, count_flops, count_params

VERSION = "Native-S0"
NUM_GENES = 20
# create_model runs a dummy forward pass in train mode; batch 1 breaks BatchNorm on 1x1 maps. The native search
# uses batch_size there; 2 is enough, does not change the parameters, and only perturbs the initial BN running
# statistics (declared deviation, nss_v1_spec.md §2 / N2 report).
BUILD_BATCH = 2
FN_DICT = {
    "conv_1_1_32": {"function": "ConvBlock", "params": {"kernel": 1, "strides": 1, "filters": 32}},
    "conv_1_1_64": {"function": "ConvBlock", "params": {"kernel": 1, "strides": 1, "filters": 64}},
    "conv_3_1_32": {"function": "ConvBlock", "params": {"kernel": 3, "strides": 1, "filters": 32}},
    "conv_3_1_64": {"function": "ConvBlock", "params": {"kernel": 3, "strides": 1, "filters": 64}},
    "conv_3_1_128": {"function": "ConvBlock", "params": {"kernel": 3, "strides": 1, "filters": 128}},
    "conv_3_1_256": {"function": "ConvBlock", "params": {"kernel": 3, "strides": 1, "filters": 256}},
    "conv_5_1_32": {"function": "ConvBlock", "params": {"kernel": 5, "strides": 1, "filters": 32}},
    "conv_5_1_64": {"function": "ConvBlock", "params": {"kernel": 5, "strides": 1, "filters": 64}},
    "max_pool_2_2": {"function": "MaxPooling", "params": {"kernel": 2, "strides": 2}},
    "avg_pool_2_2": {"function": "AvgPooling", "params": {"kernel": 2, "strides": 2}},
    "no_op": {"function": "NoOp", "params": {}},
}


def _natural_key(s):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


FN_LIST = tuple(sorted(FN_DICT, key=_natural_key))


class NativeS0:
    version = VERSION
    num_genes = NUM_GENES
    alphabet_sizes = (len(FN_LIST),) * NUM_GENES
    fn_list = FN_LIST

    def decode(self, genotype) -> dict:
        g = check_genotype(genotype, self.alphabet_sizes, VERSION)
        return {"net_list": [FN_LIST[x] for x in g]}

    def encode(self, net_list) -> list:
        return [FN_LIST.index(x) for x in net_list]

    def arch_id(self, spec: dict) -> str:
        """Positional id (the S0 genotype is positional: poolings change resolution)."""
        self._check_spec(spec)
        return ids.arch_id(VERSION, {"net_list": list(spec["net_list"])})

    def arch_id_effective(self, spec: dict, resolution: int) -> str:
        """Deduplication id: without no_op and without the poolings the native builder skips at this resolution."""
        self._check_spec(spec)
        eff, h = [], int(resolution)
        for op in spec["net_list"]:
            if op == "no_op":
                continue
            if "pool" in op:
                k = FN_DICT[op]["params"]["kernel"]
                if h < k:
                    continue
                h //= FN_DICT[op]["params"]["strides"]
            eff.append(op)
        return ids.arch_id(VERSION + "_eff", {"net_list": eff, "resolution": int(resolution)})

    def _check_spec(self, spec):
        nl = spec.get("net_list") if isinstance(spec, dict) else None
        if not isinstance(nl, list) or len(nl) != NUM_GENES or any(x not in FN_DICT for x in nl):
            raise ValueError(f"not a {VERSION} spec: {spec!r}")

    def validate(self, spec, input_shape) -> list:
        try:
            self._check_spec(spec)
        except ValueError as e:
            return [str(e)]
        return []

    def _params(self, spec, input_shape, num_classes):
        return {"num_classes": int(num_classes), "input_shape": (BUILD_BATCH, *[int(x) for x in input_shape]),
                "network_config": "default", "backbone_name": None, "backbone_percentage": 1.0,
                "fn_dict": copy.deepcopy(FN_DICT), "net_list": copy.deepcopy(list(spec["net_list"])),
                "phase": "evolution"}

    def build(self, spec, input_shape, num_classes, seed):
        errs = self.validate(spec, input_shape)
        if errs:
            raise ValueError("; ".join(errs))
        torch.manual_seed(int(seed))
        return create_model(self._params(spec, input_shape, num_classes))

    def static_metrics(self, spec, input_shape, num_classes) -> dict:
        with torch.random.fork_rng(devices=[]):
            m = self.build(spec, input_shape, num_classes, seed=0)
        return {"params": count_params(m), "flops": count_flops(m, tuple(input_shape)),
                "flops_counter": FLOPS_COUNTER, "input_resolution": [int(input_shape[1]), int(input_shape[2])],
                "num_classes": int(num_classes)}
