"""Stage the NemoChonk DFlash2 sampler in the installer's temporary package."""

from hashlib import sha256
import os
import re
from pathlib import Path
import subprocess

import nemochonk_batch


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
    apply_overlay(overlay, patch, [path.name])
    if path.read_bytes() == template:
        raise ValueError("Fast sampling patch did not apply")


def apply_overlay(overlay, patch, files):
    env = os.environ.copy()
    for name in ("GIT_DIR", "GIT_WORK_TREE"):
        env.pop(name, None)
    env["GIT_CEILING_DIRECTORIES"] = str(overlay.resolve().parent)
    subprocess.run([
        "git", "-c", "core.autocrlf=false", "apply", "--no-index", "--whitespace=error-all",
        *(f"--include={name}" for name in files), patch.resolve(),
    ], cwd=overlay, env=env, check=True)


def build(package):
    """Leave the portable graph alone. The pinned Halogen sampler adds %halogen_table."""
    source = (package / "program/llm.loom").read_text()
    kernels = (package / "variants/fast_sampling/forced.loom").read_text()
    advance = "command.def public @llm_advance()"
    head = "  kernel.launch @q4_linear_262144x3072(%t9, %w1111, %adv_log) : (buffer, view<521162752xi8>, buffer)"
    ctx = "  kernel.launch @ctx_single(%adv_log, %metadata, %residual) : (buffer, buffer, buffer)"
    weight = '  %w1111 = command.parameter %r1, "aq.q4.output.weight" : view<521162752xi8>'
    for anchor in (advance, head, ctx, weight):
        if source.count(anchor) != 1:
            raise ValueError(f"Unexpected DFlash2 graph at {anchor.strip()}")
    source = source.replace(advance, kernels.rstrip() + "\n\n" + advance)
    source = source.replace(head, """  %gate_bytes = index.constant 4 : offset
  %gate = buffer.alloca<global> align(4) %gate_bytes : buffer
  kernel.launch @one_allowed_token(%metadata, %halogen_table, %gate) : (buffer, buffer, buffer)
  kernel.launch @unmasked_head[%gate](%t9, %w1111, %adv_log) : [buffer](buffer, view<521162752xi8>, buffer)
  kernel.launch @forced_head[%gate](%t9, %w1111, %adv_log, %gate) : [buffer](buffer, view<521162752xi8>, buffer, buffer)""")
    source = source.replace(ctx, ctx + """
  kernel.launch @defer_context(%gate, %residual) : (buffer, buffer)""")
    source = source.replace(weight, weight + """
  %plan_bytes = index.constant 68 : offset
  %plan = buffer.alloca<global> align(4) %plan_bytes : buffer
  kernel.launch @pending_context(%metadata, %carry, %plan) : (buffer, buffer, buffer)
  kernel.launch @restore_context[%plan](%carry, %w1111, %plan) : [buffer](buffer, view<521162752xi8>, buffer)""")
    overlay = package / "fast_sampling"
    files = ["control.loom", "prepare.loom"]
    for name in files:
        (overlay / name).write_bytes((package / "program" / name).read_bytes())
    # Older --ref targets ship the one-word probe and no batching overlay.
    # Keep their original graph and dispatch together. Never mix versions.
    directory = package / "variants/fast_sampling"
    patch = directory / "dispatch.patch"
    batch = directory / "batch.loom"
    if batch.is_file() != patch.is_file():
        raise ValueError("Incomplete NemoChonk forced-input overlay")
    if batch.is_file():
        source = nemochonk_batch.build(source, package)
        apply_overlay(overlay, patch, files)
        for name in files:
            if (overlay / name).read_bytes() == (package / "program" / name).read_bytes():
                raise ValueError(f"Missing forced-input dispatch overlay for {name}")
    (overlay / "llm.loom").write_bytes(source.encode("utf-8"))


def mounts(dest):
    overlay = dest / "fast_sampling"
    return [
        "-e", "HALOGEN_LOOM_SAMPLER=1",
        "-v", f"{overlay / Path(TEMPLATE).name}:{TEMPLATE}:ro",
        "-v", f"{overlay / 'llm.loom'}:/models/package/program/llm.loom:ro",
        "-v", f"{overlay / 'control.loom'}:/models/package/program/control.loom:ro",
        "-v", f"{overlay / 'prepare.loom'}:/models/package/program/prepare.loom:ro",
    ]
