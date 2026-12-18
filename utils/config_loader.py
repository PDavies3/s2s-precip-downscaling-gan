import os
import warnings

import yaml


class _EnvTagLoader(yaml.SafeLoader):
    pass


def _env_constructor(loader, node):
    value = loader.construct_scalar(node)
    if "${" in value and value.startswith("${") and value.endswith("}"):
        # ${VAR} or ${VAR:-default} (shell-style fallback when VAR is unset/empty).
        var_name, _, default = value[2:-1].partition(":-")
        resolved = os.environ.get(var_name) or (default or None)
        if resolved is None:
            warnings.warn(
                f"!env reference '${{{var_name}}}' has no matching environment "
                f"variable set -- using the literal string as a fallback. "
                f"Set it with: export {var_name}=/your/path"
            )
            return value
        return resolved
    return value


_EnvTagLoader.add_constructor("!env", _env_constructor)

# Repo root (this file lives in <repo>/utils/). A RELATIVE data_root is resolved
# against it -- not against the current working directory -- so a config saying
# `../era5_imerg_daily` always means "the era5_imerg_daily folder next to the
# repo", whichever directory train.py/inference.py is launched from.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_config(path):
    config = _load_config(path)
    data_root = config.get("data_root")
    if isinstance(data_root, str):
        data_root = os.path.expanduser(data_root)
        if not os.path.isabs(data_root):
            data_root = os.path.normpath(os.path.join(REPO_ROOT, data_root))
        config["data_root"] = data_root
    return config


def _load_config(path):
    path = os.path.abspath(path)
    with open(path) as f:
        config = yaml.load(f, Loader=_EnvTagLoader)

    if config is None:
        config = {}

    if "extends" in config:
        base_path = os.path.join(os.path.dirname(path), config["extends"])
        base_config = _load_config(base_path)  # recursive -- resolves multi-level `extends` chains
        merged = _deep_merge(base_config, config)
        merged.pop("extends", None)
        return merged

    return config


def _deep_merge(base, override):
    result = dict(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result
