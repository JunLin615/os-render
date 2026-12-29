import json
import sys
from pathlib import Path

from . import Session
from .runtime import diagnostic


def main():
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8-sig")
    s = Session()
    args = sys.argv[1:] or ["capabilities"]
    arg = args[0]
    if arg == "queue":
        from .durable import main as queue_main

        return queue_main(args[1:])
    if arg == "pool":
        from .jobs import serve

        return serve()
    for line in sys.stdin if arg == "serve" else [arg]:
        try:
            if arg == "serve":
                q = json.loads(line)
            elif arg == "capabilities" and len(args) == 2:
                q = dict(op=arg, topic=args[1])
            elif arg in ("doctor", "warmup", "capabilities", "devices"):
                q = dict(op=arg)
                if len(args) > 1:
                    if len(args) != 3 or args[1] != "--device":
                        raise ValueError("expected --device cpu|auto|cuda")
                    q["device"] = args[2]
            elif arg == "publish":
                q = dict(op=arg, scene=args[1], store=args[2])
            elif arg in ("verify", "prepare"):
                q = dict(
                    op=arg,
                    scene=dict(store=str(Path(args[1]).resolve()), scene_id=args[2]),
                )
            elif arg in ("store_info", "store_prune"):
                if len(args) != 2:
                    raise ValueError("expected a store directory")
                q = dict(op=arg, store=args[1])
            elif arg in (
                "estimate",
                "validate",
                "observe",
                "query",
                "dataset",
                "paths",
                "scan",
            ):
                q = json.loads(Path(args[1]).read_text(encoding="utf-8-sig"))
                if "objects" in q or q.get("schema") == "os-mech/observation/1":
                    q = dict(scene=q)
                q["op"] = arg
            else:
                q = json.loads(Path(line).read_text(encoding="utf-8-sig"))
            result = s.request(q)
            print(json.dumps(result, allow_nan=False), flush=True)
            if result.get("status") == "error" and arg != "serve":
                return 2
        except Exception as exc:
            print(json.dumps(diagnostic(exc)), flush=True)
            if arg != "serve":
                return 2
