import os
from pathlib import Path

try:
    from real_ppg import config
except ModuleNotFoundError:
    import config

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASETS = config.DATASET_DIRS


def load_env_file():
    env_path = PROJECT_ROOT / config.ENV_FILE_NAME

    if not env_path.exists():
        return

    for line in env_path.read_text().splitlines():
        line = line.strip()

        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def normalize_dataset_name(name):
    return str(name).strip().lower().replace("-", "_").replace(" ", "_")


def get_dataset_path(name):
    return DATASETS.get(normalize_dataset_name(name))


def get_active_dataset(default=None):
    load_env_file()
    return os.environ.get(config.ACTIVE_DATASET_ENV, default)


def set_active_dataset(name):
    normalized_name = normalize_dataset_name(name)

    if normalized_name not in DATASETS:
        raise ValueError(f"Unknown dataset: {name}")

    dataset_path = DATASETS[normalized_name]

    os.environ[config.ACTIVE_DATASET_ENV] = dataset_path

    env_path = PROJECT_ROOT / config.ENV_FILE_NAME

    lines = []

    if env_path.exists():
        lines = env_path.read_text().splitlines()

    updated = []

    found = False

    for line in lines:
        if line.startswith(f"{config.ACTIVE_DATASET_ENV}="):
            updated.append(f"{config.ACTIVE_DATASET_ENV}={dataset_path}")
            found = True
        else:
            updated.append(line)

    if not found:
        updated.append(f"{config.ACTIVE_DATASET_ENV}={dataset_path}")

    env_path.write_text("\n".join(updated).rstrip() + "\n")

    return {
        "success": True,
        "dataset": normalized_name,
        "path": dataset_path,
    }
