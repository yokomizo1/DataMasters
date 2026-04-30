"""Resolução de caminhos relativos ao repositório."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectPaths:
    """Diretórios padrão do projeto."""

    root: Path
    raw: Path
    interim: Path
    processed: Path
    models: Path
    figures: Path


def find_project_root(start: Path | None = None) -> Path:
    """Sobe a árvore de diretórios até encontrar a raiz do repositório."""

    current = (start or Path.cwd()).resolve()
    for candidate in [current, *current.parents]:
        if (candidate / ".git").exists() or (candidate / "requirements.txt").exists():
            return candidate
    raise FileNotFoundError("Raiz do projeto não encontrada.")


def get_project_paths(root: Path | None = None) -> ProjectPaths:
    """Retorna os caminhos padrão a partir da raiz do repositório."""

    project_root = (root or find_project_root()).resolve()
    return ProjectPaths(
        root=project_root,
        raw=project_root / "data" / "raw",
        interim=project_root / "data" / "interim",
        processed=project_root / "data" / "processed",
        models=project_root / "models",
        figures=project_root / "reports" / "figures",
    )
