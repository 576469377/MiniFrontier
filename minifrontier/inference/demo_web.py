"""Self-contained browser pages, served without external assets or a build step."""

from base64 import b64encode
from importlib.resources import files


def page(name: str) -> str:
    if name == "handbook":
        return (
            files("minifrontier.inference")
            .joinpath("web/handbook.html")
            .read_text(encoding="utf-8")
        )
    if name not in {"checkpoint", "mf1"}:
        raise ValueError("unknown demo page")
    assets = files("minifrontier.inference").joinpath("web")
    cover = b64encode(assets.joinpath("minifrontier-cover.webp").read_bytes()).decode("ascii")
    return (
        assets.joinpath(f"{name}.html")
        .read_text(encoding="utf-8")
        .replace('src="minifrontier-cover.webp"', f'src="data:image/webp;base64,{cover}"')
        .replace("<!--STYLE-->", assets.joinpath("demo.css").read_text(encoding="utf-8"))
        .replace("<!--SCRIPT-->", assets.joinpath(f"{name}.js").read_text(encoding="utf-8"))
    )
