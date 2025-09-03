#!/usr/bin/env python3
"""
Main script that orchestrates the four PDF processing components:
1. content_extractor.py - Extract paragraphs from PDFs
2. contest_retreiver.py - Build vector index and retrieve context
3. output_synthesizer.py - Synthesize context into answers
4. reference_builder.py - Build reference indices and bibliographies

Usage: python main.py "your query" pdf1.pdf pdf2.pdf [pdf3.pdf ...]
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional

# Import Document class from langchain for proper type handling
from langchain.schema import Document

class PDFPipelineOrchestrator:
    """Orchestrates the four PDF processing scripts."""
    
    def __init__(self, openai_api_key: Optional[str] = None):
        """Initialize the orchestrator."""
        if openai_api_key:
            os.environ["OPENAI_API_KEY"] = openai_api_key
        elif not os.getenv("OPENAI_API_KEY"):
            print("Warning: OPENAI_API_KEY not set. Some features may not work.")
        
        self.paragraphs_file = "paragraphs.jsonl"
        self.vector_store_dir = "chroma_summ"
        self.output_dir = "outputs"
        
        # Create output directory
        Path(self.output_dir).mkdir(exist_ok=True)
    
    def run_content_extractor(self, pdf_paths: List[str], enable_summaries: bool = False) -> str:
        """Step 1: Run content_extractor.py to extract paragraphs from PDFs."""
        print(f"🔍 Extracting content from {len(pdf_paths)} PDF(s)...")
        
        # Build command for content_extractor.py
        cmd = [sys.executable, "content_extractor.py"]
        
        # Add summarization flag if requested
        if enable_summaries:
            cmd.append("--summarize")
        
        # Add output file
        cmd.extend(["--out", self.paragraphs_file])
        
        # Add PDF files
        cmd.extend(pdf_paths)
        
        print(f"Running: {' '.join(cmd)}")
        
        try:
            result = subprocess.run(cmd, check=True, capture_output=True, text=True)
            print(result.stdout)
            if result.stderr:
                print("STDERR:", result.stderr)
            
            if os.path.exists(self.paragraphs_file):
                print(f"✅ Content extraction completed. Output: {self.paragraphs_file}")
                return self.paragraphs_file
            else:
                raise FileNotFoundError("Content extraction did not produce output file")
                
        except subprocess.CalledProcessError as e:
            print(f"❌ Content extraction failed: {e}")
            print(f"STDOUT: {e.stdout}")
            print(f"STDERR: {e.stderr}")
            raise
        except Exception as e:
            print(f"❌ Error during content extraction: {e}")
            raise
    
    def run_context_retriever(self, query: str, **retrieval_kwargs) -> List[Dict]:
        """Step 2: Run contest_retreiver.py to build index and retrieve context."""
        print(f"🔧 Building vector index and retrieving context for query: '{query}'")
        
        try:
            # Import the context retriever functions
            from contest_retreiver import load_jsonl, to_docs, build_summary_index, retrieve_context
            
            # Load the extracted paragraphs
            if not os.path.exists(self.paragraphs_file):
                raise FileNotFoundError(f"Paragraphs file {self.paragraphs_file} not found. Run content extraction first.")
            
            rows = load_jsonl(self.paragraphs_file)
            summary_docs, originals = to_docs(rows)
            print(f"  Loaded {len(summary_docs)} summary documents")
            
            # Build vector index
            vector_store = build_summary_index(summary_docs, self.vector_store_dir)
            print(f"✅ Vector index built and saved to {self.vector_store_dir}")
            
            # Retrieve context
            context_docs = retrieve_context(
                vector_store, originals, query,
                pool_k=retrieval_kwargs.get('pool_k', 60),
                max_to_score=retrieval_kwargs.get('max_to_score', 60),
                keep_k=retrieval_kwargs.get('keep_k', 12),
                score_threshold=retrieval_kwargs.get('score_threshold', 70.0),
                exclude_refs=retrieval_kwargs.get('exclude_refs', True)
            )
            
            print(f"✅ Retrieved {len(context_docs)} relevant documents")
            
            # Convert to simple dict format for easier handling
            context_data = []
            for doc in context_docs:
                context_data.append({
                    'content': doc.page_content,
                    'metadata': doc.metadata
                })
            
            return context_data
            
        except Exception as e:
            print(f"❌ Context retrieval failed: {e}")
            raise
    
    def run_output_synthesizer(self, query: str, context_docs: List[Dict]) -> str:
        """Step 3: Run output_synthesizer.py to synthesize the answer."""
        print("🧠 Running output synthesis...")
        
        if not context_docs:
            return "No relevant context found to synthesize an answer."
        
        try:
            # Import the output synthesizer
            from output_synthesizer import iterative_synthesize
            
            # Convert back to Document objects
            docs = []
            for ctx in context_docs:
                docs.append(Document(
                    page_content=ctx['content'],
                    metadata=ctx['metadata']
                ))
            
            # Run synthesis
            result = iterative_synthesize(query, docs)
            print(f"✅ Synthesis completed with {len(result.partials)} partials")
            
            return result.final_answer
            
        except Exception as e:
            print(f"❌ Output synthesis failed: {e}")
            raise
    
    def run_reference_builder(self, answer: str, context_docs: List[Dict]) -> str:
        """Step 4: Run reference_builder.py to build references and bibliography."""
        print("📚 Building references and bibliography...")
        
        try:
            # Import the reference builder functions
            from reference_builder import build_reference_index, build_bibliography, append_references
            
            # Load all documents to build reference index
            if not os.path.exists(self.paragraphs_file):
                raise FileNotFoundError(f"Paragraphs file {self.paragraphs_file} not found.")
            
            with open(self.paragraphs_file, "r", encoding="utf-8") as f:
                rows = [json.loads(line) for line in f]
            
            # Convert to Document objects for reference building
            all_docs = []
            for row in rows:
                meta = {
                    "doc_id": row["doc_id"],
                    "page": row["page"],
                    "section_path": row.get("section_path", []),
                    "is_reference_section": row["metadata"].get("is_reference_section", False),
                    "ref_markers_enum": row["metadata"].get("ref_markers_enum", []),
                    "ref_markers_named": row["metadata"].get("ref_markers_named", []),
                }
                all_docs.append(Document(
                    page_content=row["paragraph"],
                    metadata=meta
                ))
            
            # Build reference index
            ref_index = build_reference_index(all_docs)
            
            # Get doc IDs from context for scope
            scope_doc_ids = list(set(ctx['metadata'].get("doc_id", "") for ctx in context_docs))
            
            # Build bibliography
            references = build_bibliography(answer, ref_index, scope_doc_ids)
            
            # Append references to answer
            final_answer = append_references(answer, references)
            
            print(f"✅ Added {len(references)} references")
            return final_answer
            
        except Exception as e:
            print(f"❌ Reference building failed: {e}")
            raise
    
    def process_query(self, query: str, pdf_paths: List[str], enable_summaries: bool = False, **retrieval_kwargs) -> str:
        """Process a query through the entire pipeline, extracting from PDFs if needed."""
        print(f"\n🚀 Processing query: {query}")
        print("=" * 60)
        
        # Step 1: Extract content from PDFs (if not already done)
        if not os.path.exists(self.paragraphs_file):
            print("No existing paragraphs found. Starting content extraction...")
            self.run_content_extractor(pdf_paths, enable_summaries)
        else:
            print("Using existing extracted paragraphs.")
        
        # Step 2: Context retrieval
        context_docs = self.run_context_retriever(query, **retrieval_kwargs)
        
        # Step 3: Output synthesis
        answer = self.run_output_synthesizer(query, context_docs)
        
        # Step 4: Reference building
        final_answer = self.run_reference_builder(answer, context_docs)
        
        return final_answer
    
    def save_output(self, query: str, answer: str, filename: Optional[str] = None) -> str:
        """Save the output to a file."""
        if filename is None:
            # Create filename from query
            safe_query = "".join(c for c in query if c.isalnum() or c in (' ', '-', '_')).rstrip()
            safe_query = safe_query.replace(' ', '_')[:50]
            filename = f"{safe_query}.txt"
        
        output_path = Path(self.output_dir) / filename
        
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(f"Query: {query}\n")
            f.write("=" * 60 + "\n\n")
            f.write(answer)
        
        print(f"💾 Output saved to {output_path}")
        return str(output_path)

def main():
    """Main CLI interface - simplified to just take query and PDF files."""
    parser = argparse.ArgumentParser(
        description="PDF Processing Pipeline: Provide a query and PDF files to get an answer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py "What are the main findings?" paper1.pdf paper2.pdf
  python main.py "Compare different methods" *.pdf --summarize
  python main.py "Explain the results" document.pdf --openai-key YOUR_KEY
        """
    )
    
    # Main arguments
    parser.add_argument("query", help="Your question or query")
    parser.add_argument("pdfs", nargs="+", help="PDF files to process")
    
    # Optional flags
    parser.add_argument("--summarize", action="store_true", help="Enable OpenAI-powered summaries")
    parser.add_argument("--openai-key", help="OpenAI API key")
    
    # Advanced retrieval options
    parser.add_argument("--pool-k", type=int, default=60, help="Pool size for retrieval (default: 60)")
    parser.add_argument("--max-score", type=int, default=60, help="Max documents to score (default: 60)")
    parser.add_argument("--keep-k", type=int, default=12, help="Final documents to keep (default: 12)")
    parser.add_argument("--threshold", type=float, default=70.0, help="Score threshold (default: 70.0)")
    
    args = parser.parse_args()
    
    # Validate PDF files exist
    for pdf in args.pdfs:
        if not os.path.exists(pdf):
            print(f"❌ Error: PDF file '{pdf}' not found.")
            sys.exit(1)
    
    # Initialize orchestrator
    orchestrator = PDFPipelineOrchestrator(openai_api_key=args.openai_key)
    
    try:
        # Process the query through the entire pipeline
        answer = orchestrator.process_query(
            args.query,
            args.pdfs,
            enable_summaries=args.summarize,
            pool_k=args.pool_k,
            max_to_score=args.max_score,
            keep_k=args.keep_k,
            score_threshold=args.threshold
        )
        
        # Display the answer
        print("\n" + "=" * 60)
        print("🎯 ANSWER:")
        print("=" * 60)
        print(answer)
        print("=" * 60)
        
        # Save the output
        output_file = orchestrator.save_output(args.query, answer)
        print(f"\n✅ Query processed successfully!")
        print(f"📁 Answer saved to: {output_file}")
        
    except Exception as e:
        print(f"\n❌ Error processing query: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()