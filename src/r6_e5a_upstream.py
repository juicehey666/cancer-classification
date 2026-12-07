"""Load frozen experiment helpers while keeping all cache paths in E5-A."""
import ast
import importlib.util
import os
import sys

from r6_e5a_isolation import ROOT, configure


def load_frozen(name, loop_iter, restore_try=False):
    if name in sys.modules:
        return sys.modules[name]
    path = ROOT / "src" / (name + ".py")
    module = importlib.util.module_from_spec(importlib.util.spec_from_file_location(name, path))
    tree = ast.parse(path.read_bytes(), filename=str(path))
    cache_loops = [node for node in tree.body if isinstance(node, ast.For) and loop_iter(node.iter)]
    assert len(cache_loops) == 1, path
    tree.body.remove(cache_loops[0])
    if restore_try:
        blocks = [node for node in tree.body if isinstance(node, ast.Try)]
        assignments = [node for node in tree.body if isinstance(node, ast.Assign)
                       and any(isinstance(target, ast.Name) and target.id == "original_cache_env"
                               for target in node.targets)]
        assert len(blocks) == len(assignments) == 1 and len(blocks[0].body) == 1, path
        tree.body.remove(assignments[0])
        tree.body[tree.body.index(blocks[0]):tree.body.index(blocks[0]) + 1] = blocks[0].body
    sys.modules[name] = module
    try:
        exec(compile(tree, str(path), "exec"), module.__dict__)
    except BaseException:
        del sys.modules[name]
        raise
    return module


configure()
os.environ.update(ALBUMENTATIONS_OFFLINE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                  YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", YOLO_VERBOSE="false")
dfine = load_frozen("r6_e2_train_dfine", lambda expr: isinstance(expr, ast.Tuple))


def load_geometry_helpers():
    if (ROOT / "src/r6_e3_common.py").is_file():
        load_frozen("r6_e3_common", lambda expr: ast.unparse(expr) == "CACHE_ENV.items()", restore_try=True)


def cuda_device():
    physical = os.environ.get("E5A_PHYSICAL_GPU")
    uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if physical not in {"0", "1", "2"} or not uuid.startswith("GPU-"):
        raise RuntimeError("Launch through E5-A with a single allowed physical GPU UUID")
    import subprocess

    actual = subprocess.check_output(
        ["nvidia-smi", "-i", physical, "--query-gpu=uuid", "--format=csv,noheader"], text=True
    ).strip()
    if uuid != actual:
        raise RuntimeError("CUDA UUID does not match the allowed physical GPU")
    torch = dfine.torch
    assert torch.cuda.device_count() == 1
    torch.cuda.set_device(0)
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    dfine.cv2.setNumThreads(0)
    return torch.device("cuda:0")
