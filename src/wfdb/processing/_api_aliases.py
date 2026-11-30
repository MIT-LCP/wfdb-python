"""Keep established processing keyword names alongside readable ones."""

from functools import wraps
from inspect import signature


def keyword_alias(old_name, new_name):
    """Accept either keyword while displaying the new spelling in signatures."""

    def decorate(function):
        original = signature(function)
        parameters = [
            parameter.replace(name=new_name)
            if parameter.name == old_name
            else parameter
            for parameter in original.parameters.values()
        ]

        @wraps(function)
        def wrapper(*args, **kwargs):
            if new_name in kwargs:
                if old_name in kwargs:
                    raise TypeError(f"cannot specify both {old_name} and {new_name}")
                kwargs[old_name] = kwargs.pop(new_name)
            return function(*args, **kwargs)

        wrapper.__signature__ = original.replace(parameters=parameters)
        return wrapper

    return decorate
