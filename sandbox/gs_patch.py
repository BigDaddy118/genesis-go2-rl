"""Windows 上的 Genesis 兼容补丁。

解决两个环境问题，不改动 genesis-world 仓库本身（避免 `git pull` 冲突）：

1. **离线编译缓存路径**
   Quadrants 默认把缓存放在 `C:/quadrants_cache`（盘根目录），普通权限写不了，
   于是 `scene.build()` 会抛 PermissionError。这里在 `gs.init()` 之后把
   `CompileConfig.offline_cache_file_path` 改到工作区内的 `.qd_cache/`。

2. **退出时的噪音**
   进程结束时 Quadrants 仍会往默认路径刷一次 PTX 缓存并报错。它发生在 atexit，
   不影响训练结果，这里包一层 try/except 让它安静。

用法：
    import gs_patch; gs_patch.install()
    import genesis as gs
    gs.init(backend=gs.gpu, ...)
"""

import pathlib

# 工作区根目录下的 .qd_cache（本文件在 <workspace>/sandbox/ 里）
CACHE_DIR = pathlib.Path(__file__).resolve().parent.parent / ".qd_cache"

_installed = False


def install(verbose: bool = True) -> None:
    """打补丁。幂等，重复调用无副作用。必须在 gs.init() 之前调用。"""
    global _installed
    if _installed:
        return
    _installed = True

    import genesis as gs

    _orig_init = gs.init

    def init(*args, **kwargs):
        result = _orig_init(*args, **kwargs)
        try:
            from quadrants.lang import impl as qd_impl

            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            qd_impl.get_runtime().prog.config().offline_cache_file_path = str(CACHE_DIR)
            if verbose:
                print(f"[gs_patch] 编译缓存 -> {CACHE_DIR}", flush=True)
        except Exception as exc:  # 重定向失败不阻断运行，只是会变慢
            print(f"[gs_patch] 缓存重定向失败（不影响正确性）: {exc}", flush=True)
        return result

    gs.init = init

    # 吞掉 atexit 阶段默认缓存路径的报错
    try:
        import quadrants as qd
        from quadrants.lang import misc as qd_misc

        def _quiet(fn):
            def wrapper(*args, **kwargs):
                try:
                    return fn(*args, **kwargs)
                except Exception:
                    return None

            return wrapper

        if hasattr(qd, "reset"):
            qd.reset = _quiet(qd.reset)
        if hasattr(qd_misc, "reset"):
            qd_misc.reset = _quiet(qd_misc.reset)
    except Exception:
        pass
