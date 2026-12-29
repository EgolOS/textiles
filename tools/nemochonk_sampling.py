"""Stage the NemoChonk DFlash2 sampler in the installer's temporary package."""

from hashlib import sha256
import os
import re
from pathlib import Path
import subprocess


# The sampler layout and the activation of the sampling table are image-specific.
IMAGE = ("ghcr.io/peonist-ai/halogen-flash-server@sha256:"
         "b67fcd841c17e2a478eb76b1baaeae462038b9cdfe24087d14164196f2713f87")
TEMPLATE = "/usr/local/bin/halogen_genllm_sampler.loom.in"
TEMPLATE_SHA = "29e4b8ef131211f6329e118bfff624fa086f1b16c56fc99e410b478576b7f2b1"


def check_version(image):
    # Older images ship the same template. Its hash alone cannot check the runtime.
    version = subprocess.check_output([
        "podman", "image", "inspect", "--format",
        '{{index .Config.Labels "org.opencontainers.image.version"}}', image,
    ], text=True).strip()
    if not re.fullmatch(r"[0-9]+[.][0-9]+[.][0-9]+", version) or tuple(
        map(int, version.split("."))
    ) < (0, 27, 0):
        raise ValueError(f"NemoChonk --dflash requires Halogen >= 0.27.0 (found {version or 'unknown'})")


def prepare(package):
    """Read the licensed template from the same image that run.sh will use."""
    directory = package / "variants/fast_sampling"
    patch = directory / "parallel.patch"
    if not patch.is_file():
        raise ValueError("This Textiles ref does not include fast sampling")
    template = subprocess.check_output([
        "podman", "run", "--rm", "--network=none", "--entrypoint", "/bin/cat", IMAGE, TEMPLATE,
    ])
    check_version(IMAGE)
    if sha256(template).hexdigest() != TEMPLATE_SHA:
        raise ValueError("Unexpected Halogen 0.27.0 sampler template")
    overlay = package / "fast_sampling"
    overlay.mkdir()
    path = overlay / Path(TEMPLATE).name
    path.write_bytes(template)
    env = os.environ.copy()
    for name in ("GIT_DIR", "GIT_WORK_TREE"):
        env.pop(name, None)
    env["GIT_CEILING_DIRECTORIES"] = str(package.resolve())
    subprocess.run([
        "git", "-c", "core.autocrlf=false", "apply", "--no-index", "--whitespace=error-all",
        f"--include={path.name}", patch.resolve(),
    ], cwd=overlay, env=env, check=True)
    if path.read_bytes() == template:
        raise ValueError("Fast sampling patch did not apply")


def mounts(dest):
    overlay = dest / "fast_sampling"
    return ["-e", "HALOGEN_LOOM_SAMPLER=1", "-v", f"{overlay / Path(TEMPLATE).name}:{TEMPLATE}:ro"]
