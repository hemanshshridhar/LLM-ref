#!/usr/bin/env python3
"""
Environment variable loader for the PDF Processing Pipeline.
Loads configuration from config.env file and provides default values.
"""

import os
from pathlib import Path
from typing import Optional

def load_env_config(config_file: str = "config.env") -> dict:
    """
    Load environment variables from config.env file.
    Returns a dictionary with all configuration values.
    """
    config = {}
    
    # Default values
    defaults = {
        "OPENAI_API_KEY": "",
        "OPENAI_MODEL": "gpt-4o-mini",
        "OPENAI_EMBEDDING_MODEL": "text-embedding-3-small",
        "ENABLE_SUMMARIES": "false",
        "CHROMA_PERSIST_DIR": "chroma_summ",
        "CHROMA_COLLECTION_NAME": "summaries",
        "DEFAULT_POOL_K": "60",
        "DEFAULT_MAX_TO_SCORE": "60",
        "DEFAULT_KEEP_K": "12",
        "DEFAULT_SCORE_THRESHOLD": "70.0",
        "OUTPUT_DIR": "outputs",
        "PARAGRAPHS_FILE": "paragraphs.jsonl",
        "LOG_LEVEL": "INFO",
        "VERBOSE": "false",
        "USE_FAISS": "false",
        "BATCH_SIZE": "1000"
    }
    
    # Load from config.env file if it exists
    if os.path.exists(config_file):
        try:
            with open(config_file, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith('#') and '=' in line:
                        key, value = line.split('=', 1)
                        config[key.strip()] = value.strip()
            print(f"✅ Loaded configuration from {config_file}")
        except Exception as e:
            print(f"⚠️  Warning: Could not load {config_file}: {e}")
    
    # Load from actual environment variables (these take precedence)
    for key in defaults:
        env_value = os.getenv(key)
        if env_value is not None:
            config[key] = env_value
    
    # Apply defaults for missing values
    for key, default_value in defaults.items():
        if key not in config:
            config[key] = default_value
    
    # Convert string values to appropriate types
    config["ENABLE_SUMMARIES"] = config["ENABLE_SUMMARIES"].lower() == "true"
    config["VERBOSE"] = config["VERBOSE"].lower() == "true"
    config["USE_FAISS"] = config["USE_FAISS"].lower() == "true"
    config["DEFAULT_POOL_K"] = int(config["DEFAULT_POOL_K"])
    config["DEFAULT_MAX_TO_SCORE"] = int(config["DEFAULT_MAX_TO_SCORE"])
    config["DEFAULT_KEEP_K"] = int(config["DEFAULT_KEEP_K"])
    config["DEFAULT_SCORE_THRESHOLD"] = float(config["DEFAULT_SCORE_THRESHOLD"])
    config["BATCH_SIZE"] = int(config["BATCH_SIZE"])
    
    return config

def setup_environment(config_file: str = "config.env") -> dict:
    """
    Set up the environment by loading config and setting environment variables.
    Returns the configuration dictionary.
    """
    config = load_env_config(config_file)
    
    # Set environment variables
    for key, value in config.items():
        if isinstance(value, str):
            os.environ[key] = value
        else:
            os.environ[key] = str(value)
    
    # Validate critical settings
    if not config["OPENAI_API_KEY"]:
        print("⚠️  Warning: OPENAI_API_KEY not set. Some features may not work.")
        print("   Set it in config.env or as an environment variable.")
    
    return config

def get_config_value(key: str, default=None, config_file: str = "config.env") -> Optional[str]:
    """
    Get a specific configuration value.
    """
    config = load_env_config(config_file)
    return config.get(key, default)

def print_config_summary(config_file: str = "config.env"):
    """
    Print a summary of the current configuration.
    """
    config = load_env_config(config_file)
    
    print("🔧 PDF Processing Pipeline Configuration")
    print("=" * 50)
    
    # Critical settings
    print("🔑 Critical Settings:")
    api_key = config["OPENAI_API_KEY"]
    if api_key:
        print(f"  OpenAI API Key: {'*' * (len(api_key) - 8) + api_key[-8:] if len(api_key) > 8 else '***'}")
    else:
        print("  OpenAI API Key: Not set")
    
    print(f"  OpenAI Model: {config['OPENAI_MODEL']}")
    print(f"  Embedding Model: {config['OPENAI_EMBEDDING_MODEL']}")
    
    # Processing settings
    print("\n⚙️  Processing Settings:")
    print(f"  Enable Summaries: {config['ENABLE_SUMMARIES']}")
    print(f"  Output Directory: {config['OUTPUT_DIR']}")
    print(f"  Paragraphs File: {config['PARAGRAPHS_FILE']}")
    
    # Retrieval settings
    print("\n🔍 Retrieval Settings:")
    print(f"  Pool Size: {config['DEFAULT_POOL_K']}")
    print(f"  Max to Score: {config['DEFAULT_MAX_TO_SCORE']}")
    print(f"  Keep Count: {config['DEFAULT_KEEP_K']}")
    print(f"  Score Threshold: {config['DEFAULT_SCORE_THRESHOLD']}")
    
    # Performance settings
    print("\n🚀 Performance Settings:")
    print(f"  Use FAISS: {config['USE_FAISS']}")
    print(f"  Batch Size: {config['BATCH_SIZE']}")
    print(f"  Chroma Persist Dir: {config['CHROMA_PERSIST_DIR']}")

if __name__ == "__main__":
    # Test the configuration loading
    print_config_summary()
    
    print("\n" + "=" * 50)
    print("To use this configuration in your scripts:")
    print("from env_loader import setup_environment")
    print("config = setup_environment()")
    print("print(f'OpenAI Model: {config[\"OPENAI_MODEL\"]}')")
