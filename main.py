"""Verify, recompute published tables, or run the experiment on prepared inputs."""
from pathlib import Path
import runpy
import sys


def main():
    base = Path(__file__).resolve().parent
    sys.dont_write_bytecode = True
    args = sys.argv[1:]
    if not args or args == ["verify"]:
        runpy.run_path(str(base / "tools/packaging/check.py"), run_name="__main__")
    elif args == ["reproduce"]:
        runpy.run_path(str(base / "tools/packaging/check.py"), run_name="__main__")
        sys.path.insert(0, str(base / "tools/paper"))
        from analysis import reproduce
        reproduce()
    elif args[0] == "experiment":
        sys.path.insert(0, str(base / "tools"))
        from replay import main as experiment_main
        experiment_main(args[1:])
    elif args[0] == "lab":
        sys.path.insert(0, str(base / "code/AsrAttackLab/src"))
        from asr_attack_lab.cli import main as lab_main
        sys.argv = [sys.argv[0] + " lab", *args[1:]]
        lab_main()
    elif args in (["--help"], ["-h"]):
        print("python main.py [verify]     Verify archived records and checksums offline.")
        print("python main.py reproduce    Verify and rebuild six paper tables offline (NumPy).")
        print("python main.py experiment --help   Replay Common200 with external assets.")
        print("python main.py lab --help   Show the AsrAttackLab command line.")
    else:
        raise SystemExit("Unknown arguments. Use python main.py --help.")


if __name__ == "__main__":
    main()
