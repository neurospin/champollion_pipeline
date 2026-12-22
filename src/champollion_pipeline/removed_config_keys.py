"""An old --config file holding a removed dataset key (TASK-HULLDROP-BDRABCZUK-B017A142A143).

A --config file (a 1.0.0 replay file among them) may still hold a dataset key whose field is gone
(config._RETIRED_DATASET_KEYS). ConfigLoader drops it at load; settle_removed_config_keys then keeps the file as it is
or takes the key out of it, before any prompt and any stage:

- dataset.allow_removed_keys (--allow-removed-keys): one WARNING, the file left as it is;
- --plan: one WARNING, no file written, no answer read;
- --auto or no terminal: the key taken out of the file, a backup kept beside it;
- a terminal: a question asks keep or update first.
"""

import argparse
import logging

from champollion_pipeline.config import PipelineConfig, find_retired_dataset_keys, remove_dataset_key
from champollion_pipeline.input_kind_choice import InputChoiceError, is_auto, is_terminal, read_answer

logger = logging.getLogger(__name__)

KEEP_ANSWER = "keep"
UPDATE_ANSWER = "update"
ANSWERS = (KEEP_ANSWER, UPDATE_ANSWER)
KEPT_TEXT = (
    "{path}: {keys} is a removed config key; it is ignored and the file is left as it is (--allow-removed-keys)."
)
PLAN_TEXT = (
    "{path}: {keys} is a removed config key; it is ignored and --plan changes no file. Without --plan the run removes "
    "it from the file, a backup kept beside it, unless --allow-removed-keys is given."
)
REMOVED_TEXT = "{path}: removed config key {key} taken out of the file; its former content is kept in {backup}."
FAILED_TEXT = (
    "{path}: removed config key {key} could not be taken out of the file ({error}); it is ignored and the file is "
    "left as it is."
)
QUESTION = "Removed config key (keep or update): "


def settle_removed_config_keys(config: PipelineConfig, args: argparse.Namespace) -> None:
    """Settle the retired dataset keys the --config file of this run holds, before any prompt and any stage.

    Sets config.dataset.allow_removed_keys to True on the answer keep (in place, the only field it sets); removes the
    keys from the file on update; logs one WARNING per outcome. Raises InputChoiceError (exit status 1, one ERROR
    logged by ChampollionPipeline.run) on an unlisted answer or end of input.
    """
    path = getattr(args, "config", None)
    if not path:
        return
    keys = find_retired_dataset_keys(path)
    if not keys:
        return
    named = ", ".join(f"dataset.{key}" for key in keys)
    if config.dataset.allow_removed_keys:
        logger.warning(KEPT_TEXT.format(path=path, keys=named))
    elif getattr(args, "plan", False):
        logger.warning(PLAN_TEXT.format(path=path, keys=named))
    elif is_auto() or not is_terminal():
        _remove_keys(path, keys)
    elif _ask_keep_or_update(path, named) == KEEP_ANSWER:
        config.dataset.allow_removed_keys = True
        logger.warning(KEPT_TEXT.format(path=path, keys=named))
    else:
        _remove_keys(path, keys)


def _ask_keep_or_update(path: str, named: str) -> str:
    """The answer keep or update, read without the spaces around it; InputChoiceError for any other or end of input."""
    lines = [
        f"{path} holds {named}, a config key champollion-pipeline no longer reads.",
        "  keep: run the file as is, the key ignored (as --allow-removed-keys)",
        "  update: take the key out of the file, a backup of it kept beside it",
    ]
    answer = read_answer(lines, QUESTION, f"No answer was read for {named} of {path}.").strip()
    if answer not in ANSWERS:
        raise InputChoiceError(f"{answer!r} is not one of {', '.join(ANSWERS)}; main.py stops.")
    return answer


def _remove_keys(path: str, keys: list[str]) -> None:
    """Take each key out of the file at path, one WARNING each; at the first OSError one WARNING and stop."""
    for key in keys:
        try:
            backup = remove_dataset_key(path, key)
        except OSError as error:
            logger.warning(FAILED_TEXT.format(path=path, key=f"dataset.{key}", error=error))
            return
        logger.warning(REMOVED_TEXT.format(path=path, key=f"dataset.{key}", backup=backup))
