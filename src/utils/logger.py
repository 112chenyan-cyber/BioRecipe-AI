"""
src/utils/logger.py
--------------------
统一日志系统。每次运行自动生成带时间戳的日志文件，
同时支持输出到终端。

目录结构示例：
  D:/xiazai/BioRecipe AI/logs/
      run_20260531_143022.log
      run_20260601_091500.log
      ...
"""

import logging
import sys
from datetime import datetime
from pathlib import Path


def setup_logger(cfg: dict) -> logging.Logger:
    """
    根据 config.yaml 中的 [logging] 配置初始化 logger。

    Parameters
    ----------
    cfg : 完整的 config dict（即 load_config() 的返回值）

    Returns
    -------
    logging.Logger  名称为 'biorecipe' 的全局 logger
    """
    log_cfg = cfg.get("logging", {})

    log_dir   = Path(log_cfg.get("log_dir", "logs"))
    level_str = log_cfg.get("level", "INFO").upper()
    to_console = log_cfg.get("to_console", True)

    log_dir.mkdir(parents=True, exist_ok=True)

    # 每次运行用时间戳命名，不会互相覆盖
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file  = log_dir / f"run_{timestamp}.log"

    level = getattr(logging, level_str, logging.INFO)

    logger = logging.getLogger("biorecipe")
    logger.setLevel(level)
    logger.handlers.clear()   # 防止 jupyter / 重复调用时重复添加 handler

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # ── 文件 handler ──
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(level)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    # ── 终端 handler（可选）──
    if to_console:
        ch = logging.StreamHandler(sys.stdout)
        ch.setLevel(level)
        ch.setFormatter(fmt)
        logger.addHandler(ch)

    logger.info(f"{'='*60}")
    logger.info(f"BioRecipe AI — 新运行开始")
    logger.info(f"日志文件: {log_file}")
    logger.info(f"{'='*60}")

    return logger


def get_logger() -> logging.Logger:
    """在任意子模块中获取已初始化的 logger（无需传参）。"""
    return logging.getLogger("biorecipe")
