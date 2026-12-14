# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Qwen4 Gated DeltaNet decode recurrence and simulator validation."""

from models.qwen3_8_27b.decode_delta_rule import build_kernel, build_tensor_specs, golden_gdn_decode_delta_rule
from models.qwen4_35b_a3b.config import LINEAR_KEY_HEADS, LINEAR_VALUE_HEADS


_, decode_delta_rule = build_kernel(key_heads=LINEAR_KEY_HEADS, value_heads=LINEAR_VALUE_HEADS)


def main():
    import argparse

    from golden import run
    from models.qwen3_8_27b.utils import rel_frobenius

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-p", "--platform", choices=("a2a3",), default="a2a3")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--sim", action="store_true")
    args = parser.parse_args()
    for tokens in (1, 5):
        specs = build_tensor_specs(tokens, key_heads=LINEAR_KEY_HEADS, value_heads=LINEAR_VALUE_HEADS)
        result = run(
            fn=decode_delta_rule,
            specs=specs,
            golden_fn=golden_gdn_decode_delta_rule,
            config=dict(backend_type=args.platform, execution_mode=args.sim, device_id=args.device),
            compare_fn={"state": rel_frobenius(2e-6, "state"), "o": rel_frobenius(2e-3, "o")},
        )
        if not result.passed:
            raise SystemExit(f"Gated DeltaNet decode validation failed at batch {tokens}: {result.error}")


if __name__ == "__main__":
    main()
