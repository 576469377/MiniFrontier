"""Release-facing layout, links and current model entry points."""

import re
import tomllib
from importlib import import_module
from pathlib import Path
from urllib.parse import unquote

from minifrontier.catalog import default_manifest_path, inspect_current_models
from minifrontier.models.factory import model_classes

ROOT = Path(__file__).resolve().parents[1]
HTML_IMAGE = re.compile(r"""<img\b[^>]*?\ssrc\s*=\s*["']([^"']+)["']""", re.I)


def test_public_catalog_and_packaged_configuration_paths():
    assert default_manifest_path() == ROOT / "configs/models.json"
    result = inspect_current_models(default_manifest_path())
    assert set(result) == {
        "miniqwen4",
        "miniinkling2",
        "minikimik3",
        "minideepseekv4",
        "minifrontier1",
        "minideepseekv41",
        "minifrontier11",
    }
    for name, entry in result.items():
        module, class_name = entry["training_module"].rsplit(".", 1)
        assert getattr(import_module(module), class_name) is model_classes(name)[1]
    config = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert config["project"]["readme"] == "README.md"
    for filenames in config["tool"]["setuptools"]["data-files"].values():
        for pattern in filenames:
            matches = list(ROOT.glob(pattern))
            assert matches and all(path.is_file() for path in matches)


def test_local_documentation_links_resolve():
    documents = [
        *ROOT.glob("*.md"),
        *ROOT.joinpath(".github").glob("*.md"),
        *ROOT.joinpath("docs").rglob("*.md"),
        ROOT / "scripts/README.md",
    ]
    missing = []
    for document in documents:
        markup = document.read_text()
        targets = re.findall(r"\]\(([^)\n]+)\)", markup)
        targets += HTML_IMAGE.findall(markup)
        for target in targets:
            if target.startswith(("https://", "http://", "mailto:", "#")):
                continue
            relative = unquote(target.split("#", 1)[0])
            if not (document.parent / relative).exists():
                missing.append(f"{document.relative_to(ROOT)} -> {relative}")
    assert not missing, "\n".join(missing)


def test_readme_displays_the_project_cover_and_both_mf1_architectures():
    markup = (ROOT / "README.md").read_text()
    images = re.findall(r"!\[[^\]]*\]\(([^)\n]+)\)", markup) + HTML_IMAGE.findall(markup)
    assert {
        Path("docs/assets/minifrontier-cover.webp"),
        Path("docs/assets/minifrontier1-detail.svg"),
        Path("docs/assets/minifrontier11-architecture.svg"),
    } <= {Path(unquote(target.partition("#")[0])) for target in images}


def test_repository_has_only_current_model_packages():
    folders = {
        p.name
        for p in (ROOT / "minifrontier/models").iterdir()
        if p.is_dir() and p.name != "__pycache__"
    }
    assert folders == {
        "miniqwen4",
        "miniinkling2",
        "minikimik3",
        "minideepseekv4",
        "minifrontier1",
        "minifrontier11",
        "minideepseekv41",
    }
