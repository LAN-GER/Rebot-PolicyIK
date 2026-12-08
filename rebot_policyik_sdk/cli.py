"""Shared presentation for operator commands. SDK methods still raise their original exceptions."""

import argparse
import os
import sys

from . import __version__


REASONS = {
    "measured_joints_outside_limits": "实测关节角超限",
    "No such file or directory": "文件或设备不存在",
    "Permission denied": "没有访问权限",
    "unrecognized arguments": "未知参数",
    "the following arguments are required": "缺少必填参数",
    "invalid choice": "参数不在可选范围内",
    "invalid float value": "需要有效数值",
    "invalid int value": "需要整数",
    "enable acknowledgement failed": "未收到使能确认",
    "Feedback sequence went backwards": "反馈序号回退",
    "no fresh six-axis DM position feedback": "DM 六轴位置反馈未及时更新",
    "DM status": "DM 驱动状态异常",
    "shutdown failed": "驱动关闭失败",
    "pose age": "姿态反馈已过期",
    "Control fault": "控制故障",
    "目标超时": "Timed out",
    "控制器未启动": "Controller not started",
    "反馈序号重复": "Repeated feedback sequence",
    "等待完整的六轴反馈": "Waiting for six-axis feedback",
    "末端位姿不可用": "Pose unavailable",
    "规划期间进入保持": "Holding during planning",
    "无法维持六轴保持": "Cannot maintain six-axis hold",
    "Target outside joint-limited workspace": "目标超出关节工作空间",
    "maximum geometric reach": "目标超过最大臂展",
    "No collision-free joint configuration": "无可用的无碰撞终点姿态",
    "no exact collision-free path": "未找到完整无碰撞路径",
    "violates the collision model": "姿态未通过碰撞检查",
    "failed collision/limit checks": "参考未通过碰撞或限位检查",
    "Outside RS feedback limits": "实测关节角超限",
    "position register read failed": "关节位置寄存器读取失败",
    "stale feedback": "关节反馈过期",
    "reports a drive fault": "电机报告故障",
    "Joint homing timed out": "回零超时",
}


def short_reason(error):
    text = " ".join(str(error).split()) or type(error).__name__
    for fragment, translation in REASONS.items():
        if fragment in text:
            text = f"{text} / {translation}"
            break
    return text if len(text) <= 240 else text[:150] + " … " + text[-75:]


class CommandParser(argparse.ArgumentParser):
    def __init__(self, *, training_version=None, **kwargs):
        super().__init__(add_help=False, **kwargs)
        self.add_argument("-h", "--help", action="help", help="查看帮助 / Show help")
        self.versions = f"SDK {__version__}"
        if training_version:
            self.versions = f"训练/Training {training_version} | {self.versions}"
        self.versions = f"版本/Version · {self.versions}"
        self.epilog = self.versions
        self.add_argument("--version", action="version", version=self.versions,
                          help="显示版本 / Show version")

    def parse_args(self, args=None, namespace=None):
        parsed = super().parse_args(args, namespace)
        if not getattr(parsed, "worker", None):
            print(self.versions, file=sys.stderr, flush=True)
        return parsed

    def error(self, message):
        self.exit(2, f"参数错误 / Invalid arguments · {short_reason(message)}\n-h 查看用法 / See -h\n")


def run_cli(main):
    """Format uncaught errors only after the command's own cleanup has run."""
    try:
        return main()
    except KeyboardInterrupt:
        print("已中断 / Interrupted", file=sys.stderr)
        return 130
    except Exception as exc:
        if os.getenv("POLICYIK_DEBUG") == "1":
            raise
        print(f"运行失败 / Command failed · {short_reason(exc)}", file=sys.stderr)
        return 1


def quiet_planner():
    from ompl import util

    if util.getLogLevel().value < util.LOG_WARN.value:
        util.setLogLevel(util.LOG_WARN)
