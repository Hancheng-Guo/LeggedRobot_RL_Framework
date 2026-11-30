# pyright: reportAttributeAccessIssue=false
"""Compile independent MuJoCo models while retaining full textures for playback."""
import mujoco
from copy import copy


def compile_models(
    spec: mujoco.MjSpec,
    count: int,
    textured_env: int | None,
) -> list:

    if textured_env is None or count == 1:
        return [spec.compile() for _ in range(count)]

    playback = spec.compile()
    # File-backed 2D textures dominate ANYmal C replica memory. Keep material
    # indices and all geometry, including visual meshes used for self occlusion.
    for texture in spec.textures:
        if texture.type == mujoco.mjtTexture.mjTEXTURE_2D and texture.file:
            texture.file = ""
            texture.builtin = mujoco.mjtBuiltin.mjBUILTIN_FLAT
            texture.width = 2
            texture.height = 2
    replica = spec.compile()
    models = [replica]
    models.extend(copy(replica) for _ in range(count - 2))
    models.insert(textured_env, playback)
    return models
