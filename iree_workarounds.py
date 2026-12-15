"""Prepare FlatPPL's textual StableHLO for the stock IREE compiler."""

import re

# This matches the single-line form emitted by FlatPPL, including its precision.
_DYNAMIC_MATVEC = re.compile(
    r"^(?P<result>[ \t]*%[\w.$-]+ = )stablehlo\.dot_general "
    r"(?P<operands>%[\w.$-]+, %[\w.$-]+), contracting_dims = \[1\] x \[0\], "
    r"(?P<signature>precision = \[(?:DEFAULT|HIGH|HIGHEST), (?:DEFAULT|HIGH|HIGHEST)\] : "
    r"\(tensor<(?P<rows>\?|[0-9]+)x(?P<cols>\?|[0-9]+)x(?P<dtype>f32|f64)>, "
    r"tensor<(?P=cols)x(?P=dtype)>\) -> tensor<(?P=rows)x(?P=dtype)>)$",
    re.MULTILINE,
)


def apply_iree_workarounds(stablehlo: str) -> str:
    # IREE's general contraction lowering introduces an invalid dynamic reshape.
    # The forward pass has dynamic rows, the transpose pullback dynamic columns.
    def rewrite(match):
        if "?" not in (match["rows"], match["cols"]):
            return match[0]
        return (
            f"{match['result']}stablehlo.dot {match['operands']}, {match['signature']}"
        )

    return _DYNAMIC_MATVEC.sub(rewrite, stablehlo)
