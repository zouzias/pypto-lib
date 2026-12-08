# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Qwen3.5-0.8B text decoder configuration."""

from dataclasses import replace

from models.qwen3_8_27b.config import QWEN3_8_27B


QWEN3_5_0_8B = replace(
    QWEN3_8_27B,
    name="Qwen3.5-0.8B",
    hidden_size=1024,
    intermediate_size=3584,
    num_hidden_layers=24,
    linear_num_value_heads=16,
    num_attention_heads=8,
    num_key_value_heads=2,
)
