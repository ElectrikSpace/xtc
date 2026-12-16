#
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2024-2026 The XTC Project Authors
#
"""xDSL model of the ``!sdist_utils.quantized<"method", output_type>`` type."""

from xdsl.dialects.builtin import StringAttr
from xdsl.ir import Attribute, ParametrizedAttribute, TypeAttribute
from xdsl.irdl import irdl_attr_definition


@irdl_attr_definition
class QuantizedType(ParametrizedAttribute, TypeAttribute):
    """Opaque quantized element type, ``output_type`` being the dequantized type."""

    name = "sdist_utils.quantized"

    method: StringAttr
    output_type: Attribute


def quantized_type(method: str, output_type: Attribute) -> QuantizedType:
    return QuantizedType(StringAttr(method), output_type)
