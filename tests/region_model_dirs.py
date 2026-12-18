"""Region model directory layout and stage 4 evaluate command reader shared by the tests/test_generate_embeddings*.py
topic files (TASK-CODE-BDRABCZUK-73BD87657EA2, TASK-CONDA-BDRABCZUK-9B0C436CD368)."""


def make_region_logs(model_dir) -> None:
    """Create model_dir/logs/ holding an epoch=80 checkpoint, so the region has weights to evaluate."""
    ckpt_dir = model_dir / "logs" / "lightning_logs" / "version_0" / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    (ckpt_dir / "epoch=80-step=1.ckpt").write_text("placeholder")


def evaluate_model_arg(cmd: list[str]) -> str:
    """Model directory of a stage 4 evaluate command: the value of the evaluate module's own -m option.

    Stage 4 runs ``[python, "-m", <evaluate module>, "-m", <model dir>, ...]``: the first -m is the
    interpreter's and names the module, so the model directory follows the next -m after the module.
    """
    interpreter_flag = cmd.index("-m")
    return cmd[cmd.index("-m", interpreter_flag + 2) + 1]
