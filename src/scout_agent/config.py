"""Общие пределы и пути проекта."""

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parents[1]
SEED_PATH = PROJECT_ROOT / "data" / "players.json"
SKILL_ROOT = PROJECT_ROOT / "skills" / "player-comparison"
DEMO_REGISTRY = PROJECT_ROOT / "data" / "demo_registry.sqlite"
DEMO_QUEUE = PROJECT_ROOT / "data" / "demo_queue.sqlite"

PARENT_MAX_MODEL_CALLS = 6
PARENT_MAX_STEPS = 8
CHILD_MAX_MODEL_CALLS = 2
READ_MAX_ATTEMPTS = 2
QUEUE_MAX_ATTEMPTS = 3
QUEUE_CAPACITY = 10
