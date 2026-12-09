"""Export model."""

from __future__ import annotations

from pydantic import BaseModel, ValidationInfo, field_validator, model_validator


class Export(BaseModel):
    """Specify how modality should be exported."""

    as_uint8: bool = False
    channel_ids: list[int] | None = None
    channel_names: list[str] | None = None
    channel_colors: list[str] | None = None

    def to_dict(self) -> dict:
        """Export as dictionary."""
        return self.model_dump(exclude_none=True, exclude_defaults=True)

    @field_validator("channel_ids", "channel_names", "channel_colors", mode="before")
    @classmethod
    def _validate_channel_lists(cls, v, info: ValidationInfo) -> list[int] | list[str] | None:
        if v is None:
            return None
        cast = int if info.field_name == "channel_ids" else str
        return [cast(x) for x in v]

    @model_validator(mode="after")
    def _validate_lengths(self) -> Export:
        # names/colors are either one per selected channel or the full per-image list indexed by channel id
        if self.channel_ids:
            for key in ("channel_names", "channel_colors"):
                values = getattr(self, key)
                if values is not None and len(values) != len(self.channel_ids) and len(values) <= max(self.channel_ids):
                    raise ValueError(
                        f"Number of {key} ({len(values)}) must match number of channel_ids ({len(self.channel_ids)})"
                        f" or cover every channel id (up to {max(self.channel_ids)}).",
                    )
        return self
