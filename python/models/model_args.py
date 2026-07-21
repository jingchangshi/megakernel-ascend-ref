"""Base model arguments with YAML serialization and auto-registry."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import yaml

__all__ = ["BaseModelArgs"]


class BaseModelArgs:
    """Base class for model arguments with YAML serialization.

    Subclasses are automatically registered by class name, enabling
    deserialization from YAML without explicit class references.

    YAML structure::

        Model args:
          <ClassName>:
            field1: value1
            ...

    Usage::

        # Export
        args = ModelArgs()
        args.to_yaml("config.yaml")

        # Import
        args = BaseModelArgs.from_yaml("config.yaml")
    """

    _registry: dict[str, type[BaseModelArgs]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        BaseModelArgs._registry[cls.__name__] = cls

    def to_yaml(self, filepath: str | Path) -> None:
        """Export model args to a YAML file."""
        data = dataclasses.asdict(self)

        yaml_data: dict[str, Any] = {
            "Model args": {
                type(self).__name__: data,
            },
        }

        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            yaml.dump(yaml_data, f, default_flow_style=False, sort_keys=False)

    @classmethod
    def from_yaml(cls, filepath: str | Path) -> BaseModelArgs:
        """Load model args from a YAML file.

        The class name in the YAML is used to look up the registered
        subclass. Returns an instance of that subclass initialized with
        the stored field values.
        """
        with open(filepath) as f:
            yaml_data: dict[str, Any] = yaml.safe_load(f)

        model_args_section = yaml_data["Model args"]
        class_name, field_dict = next(iter(model_args_section.items()))

        target_cls = BaseModelArgs._registry.get(class_name)
        if target_cls is None:
            raise ValueError(
                f"Unknown model args class '{class_name}'. "
                f"Registered: {list(BaseModelArgs._registry.keys())}"
            )

        return target_cls(**field_dict)
