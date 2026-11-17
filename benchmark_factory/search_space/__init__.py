from .native_s0 import NativeS0
from .nss_v1a import NSSv1a

SPACES = {NativeS0.version: NativeS0, NSSv1a.version: NSSv1a}


def get_space(version: str):
    if version not in SPACES:
        raise KeyError(f"unknown space version {version!r}; known: {sorted(SPACES)}")
    return SPACES[version]()
