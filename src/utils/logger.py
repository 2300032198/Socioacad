import logging
import os
import sys
import yaml
from pathlib import Path

def setup_logger(name: str = "SocioAcadNet", log_file: str = "reports/pipeline.log", level=logging.INFO):
    """Configures structured logger for experiment and pipeline tracking."""
    Path(os.path.dirname(log_file)).mkdir(parents=True, exist_ok=True)
    
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False
    
    if not logger.handlers:
        c_handler = logging.StreamHandler(sys.stdout)
        f_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
        
        c_format = logging.Formatter("[%(asctime)s] [%(levelname)s] [%(name)s] - %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
        f_format = logging.Formatter("[%(asctime)s] [%(levelname)s] [%(filename)s:%(lineno)d] - %(message)s")
        
        c_handler.setFormatter(c_format)
        f_handler.setFormatter(f_format)
        
        logger.addHandler(c_handler)
        logger.addHandler(f_handler)
        
    return logger

def load_config(config_path: str = "configs/config.yaml") -> dict:
    """Loads configuration dictionary from YAML."""
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config
