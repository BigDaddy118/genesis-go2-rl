"""复现 gs launch 的路径，并把被吞掉的根因打印出来。

Genesis 的异常钩子只打印外层消息，真正的原因藏在 exception 的 __cause__ 里。
"""

import pathlib
import sys
import threading
import traceback

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

# 让后台线程的未捕获异常也打出来
_orig_hook = threading.excepthook


def _hook(args):
    print("\n*** 线程未捕获异常:", args.thread, flush=True)
    traceback.print_exception(args.exc_type, args.exc_value, args.exc_traceback)
    _orig_hook(args)


threading.excepthook = _hook

from genesis._main import launch

print(">>> 调用 launch(..., backend=cpu)，窗口应弹出后报错", flush=True)
try:
    launch("urdf/go2/urdf/go2.urdf", backend=None)
except BaseException as exc:
    print("\n=== 顶层异常 ===", flush=True)
    traceback.print_exception(type(exc), exc, exc.__traceback__)

    cause = exc.__cause__
    depth = 0
    while cause is not None:
        depth += 1
        print(f"\n=== 根因 第 {depth} 层: {type(cause).__name__} ===", flush=True)
        traceback.print_exception(type(cause), cause, cause.__traceback__)
        cause = cause.__cause__

    if depth == 0 and exc.__context__ is not None:
        print(f"\n=== __context__: {type(exc.__context__).__name__} ===", flush=True)
        traceback.print_exception(type(exc.__context__), exc.__context__, exc.__context__.__traceback__)
