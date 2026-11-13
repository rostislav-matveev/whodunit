from types import SimpleNamespace

import pytest

from project.prompts import PromptTemplate


# --- creation ---


def test_is_str():
    t = PromptTemplate("Hi {name}")
    assert isinstance(t, str)
    assert t == "Hi {name}"


@pytest.mark.parametrize("bad", ["{", "}", "{name", "a } b"])
def test_malformed_template_raises(bad):
    with pytest.raises(ValueError):
        PromptTemplate(bad)


@pytest.mark.parametrize("bad", ["{}", "{0}", "{1:>3}", "{0.x}", "{0[1]}"])
def test_positional_fields_raise(bad):
    with pytest.raises(ValueError, match="positional"):
        PromptTemplate(bad)


# --- fill ---


def test_fill_returns_prompt_template():
    assert type(PromptTemplate("{a}").fill(a=1)) is PromptTemplate


def test_fill_from_dict_and_kwargs():
    t = PromptTemplate("{a} {b} {c}")
    assert t.fill({"a": 1}, b=2) == "1 2 {c}"


def test_fill_with_iterable_of_pairs():
    assert PromptTemplate("{a}-{b}").fill([("a", 1), ("b", 2)]) == "1-2"


def test_fill_kwargs_override_mapping():
    assert PromptTemplate("{a}").fill({"a": 1}, a=2) == "2"


def test_fill_field_named_mapping_as_kwarg():
    assert PromptTemplate("{mapping}").fill(mapping="m") == "m"


def test_fill_nothing_returns_same_text():
    t = PromptTemplate("{a!r:>5} {b.c} {d[0]}")
    assert t.fill() == t
    assert t.fill({"x": 1}) == t


def test_fill_repeated_key():
    assert PromptTemplate("{a} and {a}").fill(a="x") == "x and x"


def test_fill_keeps_spec_and_conversion_of_missing_fields():
    t = PromptTemplate("{a!r:>8}|{b:.2f}|{c!s}")
    assert t.fill() == "{a!r:>8}|{b:.2f}|{c!s}"


def test_fill_applies_spec_and_conversion():
    t = PromptTemplate("{a!r:>8}|{b:.2f}")
    assert t.fill(a="Bo", b=3.14159) == "    'Bo'|3.14"


def test_fill_keeps_attribute_and_index_of_missing_fields():
    t = PromptTemplate("{user.name} {items[0]} {d[key]}")
    assert t.fill() == "{user.name} {items[0]} {d[key]}"


def test_fill_resolves_attribute_and_index():
    t = PromptTemplate("{user.name} {items[1]} {d[key]}")
    result = t.fill(user=SimpleNamespace(name="Bo"), items=["a", "b"], d={"key": "v"})
    assert result == "Bo b v"


def test_fill_in_several_steps():
    t = PromptTemplate("{name!r:>8} | {user.age} | {items[0]} | {missing:>5}")
    t2 = t.fill({"name": "Bo"}, items=["a"])
    assert t2 == "    'Bo' | {user.age} | a | {missing:>5}"
    t3 = t2.fill(user=SimpleNamespace(age=3), missing=7)
    assert t3 == "    'Bo' | 3 | a |     7"


# --- fields / filled ---


def test_fields_base_names_in_order_without_duplicates():
    t = PromptTemplate("{b} {a.x} {c[0]} {b!r} {a[k]:>3}")
    assert t.fields() == ["b", "a", "c"]


def test_fields_empty():
    assert PromptTemplate("no fields").fields() == []
    assert PromptTemplate("").fields() == []


def test_filled():
    t = PromptTemplate("{a} {b}")
    assert not t.filled()
    assert not t.fill(a=1).filled()
    assert t.fill(a=1, b=2).filled()


# --- concatenation ---


def test_add_returns_prompt_template():
    result = PromptTemplate("{a}") + " {b}"
    assert type(result) is PromptTemplate
    assert result.fields() == ["a", "b"]


def test_radd_returns_prompt_template():
    result = "{b} " + PromptTemplate("{a}")
    assert type(result) is PromptTemplate
    assert result.fields() == ["b", "a"]


def test_add_two_templates():
    result = PromptTemplate("{a}") + PromptTemplate("{b}")
    assert type(result) is PromptTemplate
    assert result == "{a}{b}"


def test_add_non_str_raises_type_error():
    with pytest.raises(TypeError):
        PromptTemplate("a") + 1
    with pytest.raises(TypeError):
        1 + PromptTemplate("a")


def test_add_producing_invalid_template_raises():
    with pytest.raises(ValueError):
        PromptTemplate("a") + "{"


def test_other_str_methods_return_plain_str():
    assert type(PromptTemplate("{a}").upper()) is str
