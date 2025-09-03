#!/usr/bin/env python3
"""
Test script to verify all dependencies and imports work correctly.
Run this before using the main pipeline to identify any issues.
"""

import sys
import importlib

def test_import(module_name, description):
    """Test if a module can be imported successfully."""
    try:
        importlib.import_module(module_name)
        print(f"✅ {description}: {module_name}")
        return True
    except ImportError as e:
        print(f"❌ {description}: {module_name} - {e}")
        return False
    except Exception as e:
        print(f"⚠️  {description}: {module_name} - {e}")
        return False

def test_script_imports():
    """Test if all the individual script modules can be imported."""
    print("🔍 Testing script imports...")
    print("=" * 50)
    
    scripts = [
        ("content_extractor", "Content Extractor"),
        ("contest_retreiver", "Context Retriever"), 
        ("output_synthesizer", "Output Synthesizer"),
        ("reference_builder", "Reference Builder")
    ]
    
    all_good = True
    for script, description in scripts:
        if not test_import(script, description):
            all_good = False
    
    return all_good

def test_function_imports():
    """Test if specific functions can be imported from the scripts."""
    print("\n🔍 Testing function imports...")
    print("=" * 50)
    
    functions_to_test = [
        # Context retriever functions
        ("contest_retreiver", "load_jsonl", "load_jsonl function"),
        ("contest_retreiver", "to_docs", "to_docs function"),
        ("contest_retreiver", "build_summary_index", "build_summary_index function"),
        ("contest_retreiver", "retrieve_context", "retrieve_context function"),
        
        # Output synthesizer functions
        ("output_synthesizer", "iterative_synthesize", "iterative_synthesize function"),
        ("output_synthesizer", "SynthesisResult", "SynthesisResult class"),
        
        # Reference builder functions
        ("reference_builder", "build_reference_index", "build_reference_index function"),
        ("reference_builder", "build_bibliography", "build_bibliography function"),
        ("reference_builder", "append_references", "append_references function"),
    ]
    
    all_good = True
    for module_name, func_name, description in functions_to_test:
        try:
            module = importlib.import_module(module_name)
            if hasattr(module, func_name):
                print(f"✅ {description}: {module_name}.{func_name}")
            else:
                print(f"❌ {description}: {module_name}.{func_name} not found")
                all_good = False
        except Exception as e:
            print(f"❌ {description}: {module_name}.{func_name} - {e}")
            all_good = False
    
    return all_good

def test_langchain_imports():
    """Test if LangChain components can be imported."""
    print("\n🔍 Testing LangChain imports...")
    print("=" * 50)
    
    langchain_components = [
        ("langchain.schema", "Document", "LangChain Document class"),
        ("langchain_openai", "ChatOpenAI", "OpenAI Chat model"),
        ("langchain_openai", "OpenAIEmbeddings", "OpenAI Embeddings"),
        ("langchain_community.vectorstores", "Chroma", "Chroma vector store"),
    ]
    
    all_good = True
    for module_name, component_name, description in langchain_components:
        try:
            module = importlib.import_module(module_name)
            if hasattr(module, component_name):
                print(f"✅ {description}: {module_name}.{component_name}")
            else:
                print(f"❌ {description}: {module_name}.{component_name} not found")
                all_good = False
        except Exception as e:
            print(f"❌ {description}: {module_name}.{component_name} - {e}")
            all_good = False
    
    return all_good

def test_other_dependencies():
    """Test other important dependencies."""
    print("\n🔍 Testing other dependencies...")
    print("=" * 50)
    
    other_deps = [
        ("pdfminer.high_level", "extract_pages", "PDFMiner extract_pages"),
        ("tiktoken", "encoding_for_model", "TikToken tokenizer"),
        ("numpy", "array", "NumPy array"),
        ("pandas", "DataFrame", "Pandas DataFrame"),
    ]
    
    all_good = True
    for module_name, component_name, description in other_deps:
        try:
            module = importlib.import_module(module_name)
            if hasattr(module, component_name):
                print(f"✅ {description}: {module_name}.{component_name}")
            else:
                print(f"❌ {description}: {module_name}.{component_name} not found")
                all_good = False
        except Exception as e:
            print(f"❌ {description}: {module_name}.{component_name} - {e}")
            all_good = False
    
    return all_good

def main():
    """Run all dependency tests."""
    print("🚀 PDF Processing Pipeline - Dependency Test")
    print("=" * 60)
    
    # Test all imports
    script_imports_ok = test_script_imports()
    function_imports_ok = test_function_imports()
    langchain_imports_ok = test_langchain_imports()
    other_deps_ok = test_other_dependencies()
    
    # Summary
    print("\n" + "=" * 60)
    print("📊 TEST SUMMARY")
    print("=" * 60)
    
    all_tests_passed = all([
        script_imports_ok,
        function_imports_ok,
        langchain_imports_ok,
        other_deps_ok
    ])
    
    if all_tests_passed:
        print("🎉 All tests passed! The pipeline should work correctly.")
        print("\nYou can now run:")
        print("python main.py 'Your question here' document.pdf")
    else:
        print("❌ Some tests failed. Please fix the issues before running the pipeline.")
        print("\nCommon solutions:")
        print("1. Install missing packages: pip install -r requirements.txt")
        print("2. Check if all script files are present and not empty")
        print("3. Verify Python version compatibility (3.8+)")
        print("4. Set OPENAI_API_KEY environment variable if needed")
    
    return all_tests_passed

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
