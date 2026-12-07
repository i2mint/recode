# recode.util

Utils for use throughout the package

### Functions

| [`get_struct`](#recode.util.get_struct)(type_or_str)   | The struct format character for a type (or the `str` of one, as before).   |
|----------------------------------------------------------------------------|----------------------------------------------------------------------------|
| [`list_of_dicts`](#recode.util.list_of_dicts)(cols, vals) |                                                                            |
| [`spy`](#recode.util.spy)(iterable[, n])        |                                                                            |
| [`take`](#recode.util.take)(n, iterable)         |                                                                            |

### recode.util.get_struct(type_or_str)

The struct format character for a type (or the `str` of one, as before).

Looks the type up in the registry of [`recode.formats`](recode.formats.html.md#module-recode.formats) (extend it with
`register_struct_format`).

```pycon
>>> assert get_struct(type(1)) == 'h'
>>> assert get_struct(type(1.001)) == 'd'
>>> assert get_struct("<class 'float'>") == 'd'
```

### recode.util.list_of_dicts(cols, vals)

```pycon
>>> cols = ['foo', 'bar']
>>> vals = [[1,2], [3,4], [5,6]]
>>> list_of_dicts(cols, vals)
[{'foo': 1, 'bar': 2}, {'foo': 3, 'bar': 4}, {'foo': 5, 'bar': 6}]
```

### recode.util.spy(iterable, n=1)

```pycon
>>> peek, it = spy([1,2,3], 1)
>>> assert peek == [1]
>>> assert next(it) == 1
>>> assert list(it) == [2,3]
```

### recode.util.take(n, iterable)

```pycon
>>> assert take(3, [1,2,3,4,5]) == [1,2,3]
```
