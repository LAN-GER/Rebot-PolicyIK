"""Legacy command for the B601-RS pose-control example."""

from pathlib import Path
from runpy import run_path

main = run_path(str(Path(__file__).with_name("7_arm_ik_control.py")))["main"]

if __name__ == "__main__":
    raise SystemExit(main())
