"""
Utils for use throughout the package
"""

from itertools import islice, chain


def take(n, iterable):
    """
    >>> assert take(3, [1,2,3,4,5]) == [1,2,3]
    """
    return list(islice(iterable, n))


def spy(iterable, n=1):
    """
    >>> peek, it = spy([1,2,3], 1)
    >>> assert peek == [1]
    >>> assert next(it) == 1
    >>> assert list(it) == [2,3]
    """
    it = iter(iterable)
    head = take(n, it)

    return head.copy(), chain(head, it)


from recode.formats import (
    struct_format_of,
    type_to_struct,
)  # type_to_struct: read-only alias


def get_struct(type_or_str):
    """The struct format character for a type (or the ``str`` of one, as before).

    Looks the type up in the registry of :mod:`recode.formats` (extend it with
    ``register_struct_format``).

    >>> assert get_struct(type(1)) == 'h'
    >>> assert get_struct(type(1.001)) == 'd'
    >>> assert get_struct("<class 'float'>") == 'd'
    """
    if isinstance(type_or_str, str):
        return type_to_struct[type_or_str]
    return struct_format_of(type_or_str)


def list_of_dicts(cols, vals):
    """
    >>> cols = ['foo', 'bar']
    >>> vals = [[1,2], [3,4], [5,6]]
    >>> list_of_dicts(cols, vals)
    [{'foo': 1, 'bar': 2}, {'foo': 3, 'bar': 4}, {'foo': 5, 'bar': 6}]
    """
    return [dict(zip(cols, group)) for group in vals]
