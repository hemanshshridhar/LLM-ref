#!/usr/bin/env python3
"""
Setup script for the PDF Processing Pipeline.
Installs dependencies and sets up the environment.
"""

import os
import sys
import subprocess
from pathlib import Path

def run_command(cmd, description):
    """Run a command and handle errors."""
    print(f"🔧 {description}...")
    try:
        result = subprocess.run(cmd, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        if result.stdout:
            print(result.stdout)
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed: {e}")
        if e.stdout:
            print("STDOUT:", e.stdout)
        if e.stderr:
            print("STDERR:", e.stderr)
        return False
    except Exception as e:
        print(f"❌ {description} failed: {e}")
        return False

def check_python_version():
    """Check if Python version is compatible."""
    print("🐍 Checking Python version...")
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print(f"❌ Python {version.major}.{version.minor} detected. Python 3.8+ is required.")
        return False
    print(f"✅ Python {version.major}.{version.minor}.{version.micro} is compatible")
    return True

def install_dependencies():
    """Install required Python packages."""
    print("📦 Installing dependencies...")
    
    # Check if pip is available
    try:
        subprocess.run([sys.executable, "-m", "pip", "--version"], check=True, capture_output=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("❌ pip not found. Please install pip first.")
        return False
    
    # Install from requirements.txt
    if os.path.exists("requirements.txt"):
        return run_command(
            f"{sys.executable} -m pip install -r requirements.txt",
            "Installing packages from requirements.txt"
        )
    else:
        print("⚠️  requirements.txt not found. Installing core packages manually...")
        core_packages = [
            "pdfminer.six>=20221105",
            "chromadb>=0.4.0",
            "langchain>=0.1.0",
            "langchain-openai>=0.1.0",
            "langchain-community>=0.0.20",
            "openai>=1.0.0",
            "tiktoken>=0.5.0",
            "numpy>=1.21.0",
            "pandas>=1.3.0"
        ]
        
        for package in core_packages:
            if not run_command(
                f"{sys.executable} -m pip install {package}",
                f"Installing {package}"
            ):
                return False
        return True

def create_directories():
    """Create necessary directories."""
    print("📁 Creating directories...")
    
    directories = ["outputs", "chroma_summ"]
    
    for directory in directories:
        Path(directory).mkdir(exist_ok=True)
        print(f"✅ Created directory: {directory}")
    
    return True

def setup_environment():
    """Set up environment configuration."""
    print("🔧 Setting up environment...")
    
    # Check if config.env exists
    if not os.path.exists("config.env"):
        print("⚠️  config.env not found. Please create it with your OpenAI API key.")
        print("   You can copy from config.env.example and fill in your values.")
        return False
    
    # Test environment loading
    try:
        from env_loader import setup_environment
        config = setup_environment()
        
        if not config.get("OPENAI_API_KEY"):
            print("⚠️  OPENAI_API_KEY not set in config.env")
            print("   Please add your OpenAI API key to config.env")
            return False
        
        print("✅ Environment configuration loaded successfully")
        return True
        
    except ImportError as e:
        print(f"❌ Could not import env_loader: {e}")
        return False
    except Exception as e:
        print(f"❌ Environment setup failed: {e}")
        return False

def test_imports():
    """Test if all required modules can be imported."""
    print("🧪 Testing imports...")
    
    try:
        # Test core imports
        import pdfminer.high_level
        import langchain.schema
        import langchain_openai
        import langchain_community.vectorstores
        import tiktoken
        import numpy
        import pandas
        
        print("✅ All core modules imported successfully")
        return True
        
    except ImportError as e:
        print(f"❌ Import test failed: {e}")
        return False

def run_dependency_test():
    """Run the dependency test script."""
    print("🔍 Running dependency tests...")
    
    if os.path.exists("test_dependencies.py"):
        return run_command(
            f"{sys.executable} test_dependencies.py",
            "Running dependency tests"
        )
    else:
        print("⚠️  test_dependencies.py not found. Skipping dependency tests.")
        return True

def main():
    """Main setup function."""
    print("🚀 PDF Processing Pipeline Setup")
    print("=" * 50)
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Install dependencies
    if not install_dependencies():
        print("❌ Failed to install dependencies. Please check the errors above.")
        sys.exit(1)
    
    # Create directories
    if not create_directories():
        print("❌ Failed to create directories.")
        sys.exit(1)
    
    # Test imports
    if not test_imports():
        print("❌ Import tests failed. Please check your installation.")
        sys.exit(1)
    
    # Setup environment
    if not setup_environment():
        print("⚠️  Environment setup incomplete. Please configure config.env")
    
    # Run dependency tests
    if not run_dependency_test():
        print("⚠️  Some dependency tests failed. Please check the output above.")
    
    print("\n" + "=" * 50)
    print("🎉 Setup completed!")
    print("\n📋 Next steps:")
    print("1. Ensure your OpenAI API key is set in config.env")
    print("2. Place your PDF files in the current directory")
    print("3. Run: python main.py 'Your question' document.pdf")
    print("\n📚 For more information, see README.md")
    print("🔧 For configuration options, see config.env")

if __name__ == "__main__":
    main()
