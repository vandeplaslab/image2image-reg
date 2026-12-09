"""Export model."""

from __future__ import annotations

from pydantic import BaseModel, field_validator, model_validator


class Export(BaseModel):
    """Specify how modality should be exported."""

    as_uint8: bool = False
    channel_ids: list[int] | None = None
    channel_names: list[str] | None = None
    channel_colors: list[str] | None = None

    def to_dict(self) -> dict:
        """Export as dictionary."""
        return self.model_dump(exclude_none=True, exclude_defaults=True)

    @field_validator("channel_ids", mode="before")
    @classmethod
    def _validate_channel_ids(cls, v) -> list[int] | None:
        if v is None:
            return None
        return [int(x) for x in v]

    @field_validator("channel_names", mode="before")
    @classmethod
    def _validate_channel_names(cls, v) -> list[str] | None:
        if v is None:
            return None
        return [str(x) for x in v]

    @field_validator("channel_colors", mode="before")
    @classmethod
    def _validate_channel_colors(cls, v) -> list[str] | None:
        if v is None:
            return None
        return [str(x) for x in v]

    @model_validator(mode="after")
    def _validate_lengths(self) -> Export:
        if self.channel_ids is not None:
            for key in ("channel_names", "channel_colors"):
                values = getattr(self, key)
                if values is not None and len(values) != len(self.channel_ids):
                    raise ValueError(
                        f"Number of {key} ({len(values)}) must match number of channel_ids ({len(self.channel_ids)}).",
                    )
        return self
