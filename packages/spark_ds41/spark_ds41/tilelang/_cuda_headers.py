# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build-time patches for TileLang's installed CUDA template headers.

Applied once during image build (after verifying the installed TileLang wheel
RECORD) so concurrent runtime JIT compilation never mutates site-packages
headers in place.
"""

from __future__ import annotations

import os
import stat
import tempfile
from pathlib import Path

_OLD_FP4 = (
    "TL_DEVICE __nv_bfloat162\n"
    "__tl_cvt_fp4x2_to_bfloat162(const __nv_fp4x2_storage_t src) {\n"
    "  float2 tmp = __tl_cvt_fp4x2_to_float2(src);\n"
    "  return __floats2bfloat162_rn(tmp.x, tmp.y);\n"
    "}"
)

_NEW_FP4 = (
    "TL_DEVICE __nv_bfloat162\n"
    "__tl_cvt_fp4x2_to_bfloat162(const __nv_fp4x2_storage_t src) {\n"
    "#if (__CUDACC_VER_MAJOR__ > 13 ||                                              \\\n"
    "     (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)) &&             \\\n"
    "    defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)\n"
    "  uint16_t in_u16 = static_cast<uint16_t>(src);\n"
    "  unsigned int out;\n"
    "  asm volatile(\"{\\n\"\n"
    "               \".reg .b8 byte0;\\n\"\n"
    "               \"mov.b16 {byte0, _}, %1;\\n\"\n"
    "               \"cvt.rn.bf16x2.e2m1x2 %0, byte0;\\n\"\n"
    "               \"}\\n\"\n"
    "               : \"=r\"(out)\n"
    "               : \"h\"(in_u16));\n"
    "  return *reinterpret_cast<__nv_bfloat162 *>(&out);\n"
    "#else\n"
    "  float2 tmp = __tl_cvt_fp4x2_to_float2(src);\n"
    "  return __floats2bfloat162_rn(tmp.x, tmp.y);\n"
    "#endif\n"
    "}"
)

_OLD_FP8_ELIF = (
    "#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)\n"
    "  // fp8 -> half2, then two exact cvt.bf16.f16 (no fp32 detour).\n"
    "  __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(x, __NV_E4M3);\n"
    "  __nv_bfloat162_raw b;\n"
    "  asm(\"cvt.rn.bf16.f16 %0, %1;\" : \"=h\"(b.x) : \"h\"(h.x));\n"
    "  asm(\"cvt.rn.bf16.f16 %0, %1;\" : \"=h\"(b.y) : \"h\"(h.y));\n"
    "  return *reinterpret_cast<__nv_bfloat162 *>(&b);\n"
)


def resolve_tilelang_cuda_dir(tl_cuda_dir: Path | str | None = None) -> Path:
    """Return TileLang's ``src/tl_templates/cuda`` directory."""
    if tl_cuda_dir is not None:
        return Path(tl_cuda_dir)
    import tilelang  # type: ignore[import-not-found]

    return Path(tilelang.__file__).resolve().parent / "src/tl_templates/cuda"


def _atomic_write_text(target: Path, content: str) -> None:
    """Atomically replace ``target`` with ``content``, preserving file mode."""
    mode = stat.S_IMODE(target.stat().st_mode)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent),
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_name, mode)
        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _patched_fp4_text(text: str) -> str:
    if "cvt.rn.bf16x2.e2m1x2" not in text and _OLD_FP4 in text:
        return text.replace(_OLD_FP4, _NEW_FP4)
    return text


def _patched_fp8_text(text: str) -> str:
    if _OLD_FP8_ELIF in text:
        return text.replace(_OLD_FP8_ELIF, "")
    return text


def check_tilelang_cuda_headers(tl_cuda_dir: Path | str | None = None) -> tuple[str, ...]:
    """Return header filenames that still need build-time patching."""
    cuda_dir = resolve_tilelang_cuda_dir(tl_cuda_dir)
    unpatched: list[str] = []
    for name, transform in (
        ("cuda_fp4.h", _patched_fp4_text),
        ("cuda_fp8.h", _patched_fp8_text),
    ):
        header = cuda_dir / name
        if header.is_file():
            text = header.read_text(encoding="utf-8")
            if transform(text) != text:
                unpatched.append(name)
    return tuple(unpatched)


def patch_tilelang_cuda_headers(tl_cuda_dir: Path | str | None = None) -> tuple[Path, ...]:
    """Atomically apply required TileLang CUDA header patches if not yet present.

    Idempotent: headers that are already patched are never rewritten.
    """
    cuda_dir = resolve_tilelang_cuda_dir(tl_cuda_dir)
    modified: list[Path] = []
    for name, transform in (
        ("cuda_fp4.h", _patched_fp4_text),
        ("cuda_fp8.h", _patched_fp8_text),
    ):
        header = cuda_dir / name
        if not header.is_file():
            continue
        original = header.read_text(encoding="utf-8")
        updated = transform(original)
        if updated != original:
            _atomic_write_text(header, updated)
            modified.append(header)
    return tuple(modified)
