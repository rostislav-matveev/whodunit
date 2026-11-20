################################################################################
### setup logging
import logging

_msg = logging.getLogger(__name__)
_msg.setLevel(logging.INFO)

################################################################################
"""Prompt templates with partial filling of format fields."""

import re
import string

_fmt = string.Formatter()


def _base(name):
    """Return the key part of a field name: 'user.name' / 'items[0]' -> 'user' / 'items'."""
    return re.match(r"[^.\[]*", name).group()


def _raw(name, conv, spec):
    """Rebuild a replacement field from its parsed parts."""
    return "{" + name + (f"!{conv}" if conv else "") + (f":{spec}" if spec else "") + "}"


class PromptTemplate(str):
    """A str whose format fields can be filled in several steps.

    Fields whose key is not supplied are left in the string unchanged,
    including their attribute/index access, conversion and format spec.
    Literal braces ('{{', '}}') and positional fields are not supported.
    """

    def __new__(cls, *args, **kwargs):
        self = super().__new__(cls, *args, **kwargs)
        for _, name, _, _ in _fmt.parse(self):  # raises ValueError if malformed
            if name is not None and (not name or _base(name).isdigit()):
                raise ValueError(f"positional fields are not supported: {str(self)!r}")
        return self

    def fill(self, mapping=(), /, **kwargs):
        """Substitute the given keys, keeping the other fields as they are.

        Arguments are combined like dict(mapping, **kwargs).
        """
        values = dict(mapping, **kwargs)
        out = []
        for literal, name, spec, conv in _fmt.parse(self):
            out.append(literal)
            if name is not None:
                field = _raw(name, conv, spec)
                out.append(field.format_map(values) if _base(name) in values else field)
        return PromptTemplate("".join(out))

    def fields(self):
        """Return the distinct keys of the format fields, in order of appearance."""
        return list(
            dict.fromkeys(_base(name) for _, name, _, _ in _fmt.parse(self) if name is not None)
        )

    def filled(self):
        """Return True if no format fields are left."""
        return not self.fields()

    def __add__(self, other):
        result = super().__add__(other)
        return result if result is NotImplemented else PromptTemplate(result)

    def __radd__(self, other):
        if not isinstance(other, str):
            return NotImplemented
        return PromptTemplate(str.__add__(other, self))
