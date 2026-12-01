"""Load the two self-contained MAMMA modules without importing its training stack."""
from functools import lru_cache
import importlib.util
from pathlib import Path


@lru_cache(maxsize=None)
def reference_classes(root: str):
    root = Path(root)
    modules = []
    for name, relative in (
        ('vit', 'landmarks/lib/models/backbone/vit.py'),
        ('detr', 'landmarks/lib/models/models_2d/transformer_detr.py'),
    ):
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(f'MAMMA source missing: {path}. Set mamma_root or restore third_party/mamma.')
        spec = importlib.util.spec_from_file_location(f'_mamma_hands_{name}', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        modules.append(module)
    return modules[0].ViT, modules[1].TransformerDecoder, modules[1].TransformerDecoderLayer
