"""Kebab-case flags with their underscore spelling as a deprecated alias (TASK-KEBAB-BDRABCZUK-5C4806CDC6F5).

``add_kebab_argument`` declares a kebab flag (``--output-path``) and registers its underscore spelling
(``--output_path``) on the same argparse Action. Both spellings parse to the same value; help, usage and
argparse errors show only the kebab spelling; each parse that uses the underscore spelling logs one WARNING
naming the kebab spelling, through this module's logger. Standard library only (kernel layer).
"""

import argparse
import logging
import re
import weakref
from collections.abc import Collection, Sequence
from typing import Any

logger = logging.getLogger(__name__)

KEBAB_FLAG_PATTERN = re.compile(r"--[a-z0-9]+(-[a-z0-9]+)+")
DEPRECATION_MESSAGE = "%s is deprecated; use %s instead"
FLAG_PREFIX = "--"


def _underscore_spelling(kebab_flag: str) -> str:
    """The deprecated underscore spelling of kebab_flag: ``--output-path`` gives ``--output_path``."""
    return FLAG_PREFIX + kebab_flag[len(FLAG_PREFIX) :].replace("-", "_")


def _alias_action_class(base: type[argparse.Action], kebab_flag: str, underscore: str) -> type[argparse.Action]:
    """A subclass of base logging one WARNING per Namespace when the underscore spelling is used."""

    class _DeprecatedAliasAction(base):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self._warned: list[weakref.ref] = []

        def __call__(self, parser, namespace, values, option_string=None):
            if option_string is not None and option_string not in self.option_strings:
                self._warn_once(namespace)
            super().__call__(parser, namespace, values, option_string)

        def _warn_once(self, namespace: argparse.Namespace) -> None:
            # Namespace defines __eq__, so it is unhashable: match weak references by identity.
            self._warned = [ref for ref in self._warned if ref() is not None]
            if any(ref() is namespace for ref in self._warned):
                return
            self._warned.append(weakref.ref(namespace))
            logger.warning(DEPRECATION_MESSAGE, underscore, kebab_flag)

    return _DeprecatedAliasAction


def _check_post(parser: Any, kebab_flag: str, underscore: str, action: argparse.Action) -> None:
    """Postconditions of add_kebab_argument."""
    assert action.option_strings == [kebab_flag]
    assert parser._option_string_actions[kebab_flag] is action
    assert parser._option_string_actions[underscore] is action


def add_kebab_argument(
    parser: argparse.ArgumentParser | argparse._ArgumentGroup, kebab_flag: str, **kwargs: Any
) -> argparse.Action:
    """Declare kebab_flag (e.g. --output-path) on parser, with its underscore spelling as a deprecated alias.

    kwargs are those of argparse.ArgumentParser.add_argument. Returns the Action both spellings share.
    Raises ValueError when kebab_flag is not a kebab-case long flag with at least one hyphen; argparse
    raises ArgumentError when either spelling is already declared on parser.
    """
    if not KEBAB_FLAG_PATTERN.fullmatch(kebab_flag):
        raise ValueError(f"{kebab_flag!r} is not a kebab-case flag such as --output-path")
    if "option_strings" in kwargs:
        raise ValueError(f"option_strings cannot be given for {kebab_flag}")
    underscore = _underscore_spelling(kebab_flag)
    requested = kwargs.get("action")
    base = parser._registry_get("action", requested, requested)
    alias_class = _alias_action_class(base, kebab_flag, underscore)
    action = parser.add_argument(kebab_flag, underscore, **{**kwargs, "action": alias_class})
    # Both spellings stay registered for parsing; help, usage and errors read option_strings.
    action.option_strings = [kebab_flag]
    _check_post(parser, kebab_flag, underscore, action)
    return action


def strip_removed_option(argv: Sequence[str], names: Collection[str]) -> tuple[list[str], bool]:
    """argv without each occurrence of an option of names, and whether one was there.

    A token in names goes with the token after it, when there is one (its value); a token whose text before the
    first "=" is in names goes alone. Every other token keeps its place. Pure: the caller logs its own WARNING.
    """
    kept: list[str] = []
    is_found = False
    tokens = iter(argv)
    for token in tokens:
        if token in names:
            is_found = True
            next(tokens, None)
        elif token.split("=", 1)[0] in names:
            is_found = True
        else:
            kept.append(token)
    return kept, is_found
