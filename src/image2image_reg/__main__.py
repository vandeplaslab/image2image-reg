"""Entry point for `python -m image2image_reg` (same as the `i2reg` command)."""

import sys
import typing as ty


def main() -> ty.Any:
    """Main entry point for the i2reg CLI."""
    from image2image_reg.cli import main

    return main()


if __name__ == "__main__":
    sys.exit(main())
