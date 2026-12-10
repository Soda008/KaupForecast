"""
Hyperparameter descriptions shared by every model catalog.

Each model in a catalog lists its tunable settings as `Param` objects. The UI
builds widgets from them, config_io validates saved values against them, and
the model modules use `resolve()` to turn saved values into constructor
arguments. Adding a hyperparameter to a model means adding one Param line.
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Param:
    name: str                      # constructor argument name
    kind: str                      # "int", "float", "choice", "bool", "int_list"
    default: object
    label: str = ""
    help: str = ""
    min: float | None = None
    max: float | None = None
    step: float | None = None
    options: tuple = ()            # for kind == "choice"

    @property
    def display(self) -> str:
        return self.label or self.name.replace("_", " ").capitalize()


@dataclass(frozen=True)
class ModelInfo:
    name: str                      # catalog key, e.g. "AutoARIMA"
    library: str                   # "statsforecast" | "mlforecast" | "neuralforecast"
    description: str
    docs: str                      # link to the documentation page
    params: tuple = ()
    builder: object = None         # callable(params: dict, ctx: dict) -> model object
    native_intervals: bool = False # model can produce its own (non-conformal) intervals
    supports_exog: bool = False
    is_auto: bool = False          # automatic hyperparameter search (Auto* models)
    extra: dict = field(default_factory=dict)

    def defaults(self) -> dict:
        return {p.name: p.default for p in self.params}


def parse_int_list(text) -> list[int]:
    """'1, 2, 4' -> [1, 2, 4]. Raises ValueError with a readable message."""
    if isinstance(text, (list, tuple)):
        return [int(v) for v in text]
    try:
        values = [int(part) for part in str(text).replace(";", ",").split(",") if part.strip()]
    except ValueError:
        raise ValueError(f"Expected whole numbers separated by commas, got '{text}'.")
    if not values:
        raise ValueError("Enter at least one number.")
    return values


def coerce(param: Param, value):
    """
    Return `value` converted to the param's type, or raise ValueError.
    Used when loading configs and before building models.
    """
    if param.kind == "bool":
        if isinstance(value, bool):
            return value
        raise ValueError(f"{param.display} must be true/false.")
    if param.kind == "choice":
        if value in param.options:
            return value
        raise ValueError(f"{param.display} must be one of {list(param.options)}.")
    if param.kind == "int_list":
        values = parse_int_list(value)
        if param.min is not None and min(values) < param.min:
            raise ValueError(f"{param.display}: every value must be at least {param.min}.")
        return ", ".join(str(v) for v in values)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{param.display} must be a number.")
    value = int(value) if param.kind == "int" else float(value)
    if param.kind == "int" and isinstance(value, float) and not value.is_integer():
        raise ValueError(f"{param.display} must be a whole number.")
    if param.min is not None and value < param.min:
        raise ValueError(f"{param.display} must be at least {param.min}.")
    if param.max is not None and value > param.max:
        raise ValueError(f"{param.display} must be at most {param.max}.")
    return value


def clean_params(info: ModelInfo, params: dict) -> tuple[dict, list[str]]:
    """Fill missing params with defaults and replace invalid ones. Returns (params, warnings)."""
    out, warnings = {}, []
    for p in info.params:
        if p.name not in params:
            out[p.name] = p.default
            continue
        try:
            out[p.name] = coerce(p, params[p.name])
        except ValueError as e:
            warnings.append(f"{info.name}: {e} Using default {p.default!r}.")
            out[p.name] = p.default
    return out, warnings


def resolve(info: ModelInfo, params: dict) -> dict:
    """Constructor-ready kwargs: int lists become Python lists."""
    out = {}
    for p in info.params:
        value = params.get(p.name, p.default)
        out[p.name] = parse_int_list(value) if p.kind == "int_list" else value
    return out


# Small helpers so catalogs read like a table.
def I(name, default, lo=None, hi=None, help="", label="", step=None):  # noqa: E743
    return Param(name, "int", default, label, help, lo, hi, step)


def F(name, default, lo=None, hi=None, help="", label="", step=None):
    return Param(name, "float", default, label, help, lo, hi, step)


def C(name, default, options, help="", label=""):
    return Param(name, "choice", default, label, help, options=tuple(options))


def B(name, default, help="", label=""):
    return Param(name, "bool", default, label, help)


def L(name, default, help="", label="", lo=1):
    return Param(name, "int_list", default, label, help, lo)
