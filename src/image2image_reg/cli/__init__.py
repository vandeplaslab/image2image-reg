"""Init."""

from __future__ import annotations

import sys

import click
from click_groups import GroupedGroup
from image2image_io.cli.convert import convert
from image2image_io.cli.transform import transform
from koyo.compat import enable_compat
from koyo.typing import PathLike
from loguru import logger

from image2image_reg import __version__
from image2image_reg.cli._common import set_logger
from image2image_reg.cli.elastix import elastix
from image2image_reg.cli.fiducial import fiducial
from image2image_reg.cli.merge import merge
from image2image_reg.cli.simple_valis import simple_valis
from image2image_reg.cli.valis import valis
from image2image_reg.workflows.valis import is_valis_enabled

enable_compat()


@click.group(
    context_settings={
        "help_option_names": ["-h", "--help"],
        "max_content_width": 120,
        "ignore_unknown_options": True,
    },
    cls=GroupedGroup,
)
@click.pass_context
@click.version_option(__version__, prog_name="i2reg")
@click.option(
    "--dev",
    help="Flat to indicate that CLI should run in development mode and catch all errors.",
    default=False,
    is_flag=True,
    show_default=True,
)
@click.option(
    "--no_color",
    help="Flag to disable colored logs (essential when logging to file).",
    default=False,
    is_flag=True,
    show_default=True,
)
@click.option(
    "--quiet",
    "-q",
    is_flag=True,
    default=False,
    help="Minimal output - only errors and exceptions will be shown.",
)
@click.option("--debug", is_flag=True, default=False, help="Maximum output - all messages will be shown.")
@click.option(
    "--verbose",
    "-v",
    default=0,
    count=True,
    help="Verbose output. This is additive flag so `-v` will print `DEBUG` messages and `-vv` will print `TRACE`"
    " information.",
)
@click.option(
    "--log",
    help="Write logs to file (specify log path).",
    type=click.Path(exists=False, resolve_path=True, file_okay=True, dir_okay=False),
    default=None,
    show_default=True,
)
def cli(
    ctx: click.Context,
    quiet: bool = False,
    debug: bool = False,
    verbose: int = 0,
    no_color: bool = False,
    dev: bool = False,
    log: PathLike | None = None,
) -> None:
    """Launch registration app."""
    from koyo.faulthandler import install_segfault_handler
    from koyo.hooks import install_debugger_hook, uninstall_debugger_hook
    from koyo.system import IS_MAC, running_as_pyinstaller_app

    if "-h" not in sys.argv and "--help" not in sys.argv:
        if dev:
            from image2image_reg.utils._platformdirs import USER_LOG_DIR

            if USER_LOG_DIR:
                install_segfault_handler(USER_LOG_DIR)
            if running_as_pyinstaller_app():
                click.echo("Developer mode is disabled in bundled app.")
                dev = False

        # verbosity is multiplied by 10 to get the loguru level: 0=TRACE, 1=DEBUG, 2=INFO, 4=ERROR
        if dev or debug or verbose >= 2:
            verbosity = 0
        elif verbose == 1:
            verbosity = 1
        elif quiet:
            verbosity = 4
        else:
            verbosity = 2

        set_logger(verbosity, no_color, log)
        logger.trace(f"Executed command: {sys.argv}")
        if dev:
            install_debugger_hook()
            logger.debug("Debugger hook installed.")
        else:
            uninstall_debugger_hook()

        if IS_MAC:
            import os

            os.environ["OBJC_DISABLE_INITIALIZE_FORK_SAFETY"] = "YES"
            logger.trace("Disabled OBJC fork safety on macOS.")


cli.add_command(elastix, help_group="Registration")
cli.add_command(fiducial, help_group="Registration")
# Valis is disabled by default (see `is_valis_enabled`); the code is kept so it can be re-enabled.
if valis and is_valis_enabled():
    cli.add_command(valis, help_group="Registration")
if simple_valis and is_valis_enabled():
    cli.add_command(simple_valis, help_group="Registration")
cli.add_command(convert, help_group="Utility")
cli.add_command(merge, help_group="Utility")
if transform:
    cli.add_command(transform, help_group="Utility")


def main() -> None:
    """Execute the "i2reg" command line program."""
    from multiprocessing import freeze_support, set_start_method

    freeze_support()
    if sys.platform == "darwin":
        set_start_method("spawn", True)
    cli.main(windows_expand_args=False)


if __name__ == "__main__":
    main()
