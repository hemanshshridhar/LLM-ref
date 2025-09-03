#!/usr/bin/env python3
"""
Example usage of the PDF Processing Pipeline
This script demonstrates how to use the system programmatically.
"""

import os
from main import PDFPipelineOrchestrator

def main():
    """Example workflow using the PDF pipeline orchestrator."""
    
    # Initialize the orchestrator
    # You can either set OPENAI_API_KEY environment variable or pass it here
    orchestrator = PDFPipelineOrchestrator()
    
    print("🚀 PDF Processing Pipeline Example")
    print("=" * 50)
    
    # Example 1: Extract content from PDFs
    print("\n📚 Example 1: Extracting content from PDFs")
    print("Note: This requires actual PDF files. Replace with your PDF paths.")
    
    # Uncomment and modify these lines to actually run:
    # pdf_files = ["paper1.pdf", "paper2.pdf"]
    # if all(os.path.exists(f) for f in pdf_files):
    #     orchestrator.run_content_extractor(pdf_files)
    # else:
    #     print("PDF files not found. Skipping extraction step.")
    
    print("(Skipping extraction - no PDF files provided)")
    
    # Example 2: Process a query (requires extracted content)
    print("\n🔍 Example 2: Processing a query")
    print("Note: This requires the paragraphs.jsonl file from step 1.")
    
    if os.path.exists("paragraphs.jsonl"):
        try:
            query = "What are the main findings about machine learning?"
            print(f"Query: {query}")
            
            answer = orchestrator.process_query(query)
            print(f"\nAnswer: {answer[:200]}...")
            
            # Save the output
            output_file = orchestrator.save_output(query, answer, "example_result.txt")
            print(f"Result saved to: {output_file}")
            
        except Exception as e:
            print(f"Error processing query: {e}")
            print("Make sure you have extracted content from PDFs first.")
    else:
        print("No paragraphs.jsonl found. Run extraction first.")
    
    # Example 3: Interactive mode setup
    print("\n💬 Example 3: Interactive mode")
    print("To use interactive mode, run:")
    print("python main.py interactive")
    
    # Example 4: Custom retrieval parameters
    print("\n⚙️ Example 4: Custom retrieval parameters")
    print("You can customize retrieval behavior:")
    print("- pool_k: How many documents to consider initially")
    print("- max_to_score: Maximum documents to score with LLM")
    print("- keep_k: Final number of documents to use")
    print("- score_threshold: Minimum relevance score")
    
    # Example 5: Programmatic batch processing
    print("\n🔄 Example 5: Batch processing")
    print("You can process multiple queries programmatically:")
    
    example_queries = [
        "What are the key methodologies?",
        "What are the main results?",
        "What are the limitations discussed?"
    ]
    
    print("Example queries:")
    for i, q in enumerate(example_queries, 1):
        print(f"  {i}. {q}")
    
    # Example 6: Running individual pipeline steps
    print("\n🔧 Example 6: Running individual pipeline steps")
    print("You can run each step independently:")
    print("1. orchestrator.run_content_extractor(pdf_files)")
    print("2. orchestrator.run_context_retriever(query)")
    print("3. orchestrator.run_output_synthesizer(query, context)")
    print("4. orchestrator.run_reference_builder(answer, context)")
    
    print("\n" + "=" * 50)
    print("🎯 To get started:")
    print("1. Place your PDF files in the current directory")
    print("2. Run: python main.py extract *.pdf")
    print("3. Run: python main.py query 'Your question here'")
    print("4. Or use: python main.py interactive")
    print("\nFor more options, run: python main.py --help")

if __name__ == "__main__":
    main()
