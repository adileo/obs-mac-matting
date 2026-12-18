#!/usr/bin/env python3
"""Split Background Matting V2 (onnx_mobilenetv2_hd.onnx) into two ONNX models.

- base:   src, bgr -> pha_sm, err_sm, fgr/hidden features   (static shapes: CoreML / Neural Engine)
- refine: src, bgr, base outputs -> pha                     (data-dependent patch selection: CPU)

CoreML can't run the refiner (it selects a different number of patches every frame, sometimes
zero), but it runs the base network, which is about half the work. The split is exact: the
chained models give the same matte as the original one.

Usage: pip install onnx && python3 tools/split_bgm.py onnx_mobilenetv2_hd.onnx <out_dir>
The original model is MIT-licensed (https://github.com/PeterL1n/BackgroundMattingV2).
"""
import sys
import onnx
from onnx import utils


def main():
    src_model, out_dir = sys.argv[1], sys.argv[2]
    m = onnx.load(src_model)
    producer = {o: n for n in m.graph.node for o in n.output}

    # base = every node the low-resolution outputs depend on
    base, stack = set(), ["pha_sm", "fgr_sm", "err_sm"]
    while stack:
        n = producer.get(stack.pop())
        if n is None or id(n) in base:
            continue
        base.add(id(n))
        stack.extend(n.input)
    base_outputs = {o for n in m.graph.node if id(n) in base for o in n.output}
    refine_inputs = {i for n in m.graph.node if id(n) not in base for i in n.input}
    boundary = sorted(t for t in refine_inputs if t in base_outputs)
    print("boundary tensors:", boundary)

    utils.extract_model(src_model, f"{out_dir}/bgmv2_mobilenetv2_hd_base.onnx", ["src", "bgr"], boundary)
    utils.extract_model(src_model, f"{out_dir}/bgmv2_mobilenetv2_hd_refine.onnx", ["src", "bgr"] + boundary, ["pha"])


if __name__ == "__main__":
    main()
