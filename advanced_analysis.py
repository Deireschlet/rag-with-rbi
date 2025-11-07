"""
Advanced Political Unrest Analysis using LlamaIndex
This script uses LLM-powered analysis to provide deep insights into political unrest
from news articles using semantic search and intelligent querying.
"""

import pandas as pd
import os
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any
import json

from llama_index.core import (
    Document, 
    VectorStoreIndex, 
    Settings,
    StorageContext,
    load_index_from_storage
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.ollama import Ollama

# For local LLM alternative
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


class PoliticalUnrestAnalyzer:
    """Advanced analyzer for political unrest using LlamaIndex."""
    
    def __init__(self, use_local_llm: bool = False, persist_dir: str = "./storage"):
        """
        Initialize the analyzer.
        
        Args:
            use_local_llm: If True, use local Ollama. If False, use OpenAI (requires API key)
            persist_dir: Directory to persist the index
        """
        self.persist_dir = persist_dir
        self.use_local_llm = use_local_llm
        self.index = None
        self.query_engine = None
        
        # Configure LLM and embeddings
        self._configure_llm()
        
    def _configure_llm(self):
        """Configure the LLM and embedding model."""
        if self.use_local_llm:
            print("🤖 Using local Ollama LLM (llama3.2)...")
            # Use Ollama for local LLM
            Settings.llm = Ollama(model="llama3.2", request_timeout=120.0)
            # For embeddings, we'll use a simpler approach or OpenAI if available
            try:
                Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-small")
            except:
                print("⚠️  OpenAI API key not found. Using local embeddings...")
                Settings.embed_model = "local"
        else:
            # Check for OpenAI API key
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                print("⚠️  No OpenAI API key found. Switching to local Ollama...")
                self.use_local_llm = True
                self._configure_llm()
                return
            
            print("🤖 Using OpenAI GPT-4...")
            Settings.llm = OpenAI(model="gpt-4o-mini", temperature=0.1)
            Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-small")
        
        # Configure node parser
        Settings.node_parser = SentenceSplitter(chunk_size=512, chunk_overlap=50)
    
    def load_news_data(self, parquet_path: str, sample_size: int = None) -> pd.DataFrame:
        """Load news data from parquet file."""
        print(f"\n📰 Loading news data from {parquet_path}...")
        df = pd.read_parquet(parquet_path)
        
        if sample_size:
            print(f"   Sampling {sample_size} articles for faster processing...")
            df = df.sample(n=min(sample_size, len(df)), random_state=42)
        
        print(f"   ✓ Loaded {len(df)} articles")
        print(f"   Columns: {df.columns.tolist()}")
        return df
    
    def preprocess_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Preprocess and filter relevant articles."""
        print("\n🔍 Preprocessing data...")
        
        # Filter for articles with substantial text
        df = df[df['text'].str.len() > 100].copy()
        
        # Convert date if needed
        if 'load_date' in df.columns:
            df['load_date'] = pd.to_datetime(df['load_date'])
        
        # Create combined text for better context
        df['full_content'] = df.apply(
            lambda x: f"Title: {x['title']}\n\nContent: {x['text']}", 
            axis=1
        )
        
        print(f"   ✓ Preprocessed {len(df)} articles")
        return df
    
    def create_documents(self, df: pd.DataFrame) -> List[Document]:
        """Convert DataFrame to LlamaIndex Documents with metadata."""
        print("\n📄 Creating documents with metadata...")
        
        documents = []
        for idx, row in df.iterrows():
            # Create metadata
            metadata = {
                'title': row.get('title', ''),
                'url': row.get('url', ''),
                'entity': row.get('entity_of_interest', ''),
                'site': row.get('site', ''),
                'language': row.get('language', ''),
                'date': str(row.get('load_date', '')),
                'doc_id': str(idx)
            }
            
            # Create document
            doc = Document(
                text=row['full_content'],
                metadata=metadata,
                id_=str(idx)
            )
            documents.append(doc)
        
        print(f"   ✓ Created {len(documents)} documents")
        return documents
    
    def build_index(self, documents: List[Document], force_rebuild: bool = False):
        """Build or load the vector index."""
        if not force_rebuild and Path(self.persist_dir).exists():
            print("\n🔄 Loading existing index...")
            storage_context = StorageContext.from_defaults(persist_dir=self.persist_dir)
            self.index = load_index_from_storage(storage_context)
            print("   ✓ Index loaded from storage")
        else:
            print("\n🏗️  Building vector index (this may take a while)...")
            self.index = VectorStoreIndex.from_documents(
                documents,
                show_progress=True
            )
            
            # Persist index
            print(f"   💾 Persisting index to {self.persist_dir}...")
            self.index.storage_context.persist(persist_dir=self.persist_dir)
            print("   ✓ Index built and persisted")
        
        # Create query engine
        self.query_engine = self.index.as_query_engine(
            similarity_top_k=10,
            response_mode="tree_summarize"
        )
    
    def analyze_political_unrest(self) -> Dict[str, Any]:
        """Perform comprehensive political unrest analysis."""
        print("\n" + "="*80)
        print("🔥 POLITICAL UNREST ANALYSIS")
        print("="*80)
        
        analyses = {}
        
        # Define analysis queries
        queries = {
            'overview': """Analyze the overall political unrest situation across all countries 
            in these news articles. Identify the main regions and countries experiencing 
            significant political instability, protests, or conflicts. Provide a summary 
            with specific examples.""",
            
            'trends': """What are the main trends and patterns of political unrest visible 
            in these news articles? Are there common causes, escalation patterns, or 
            types of protests? Provide specific examples and dates.""",
            
            'severity': """Identify and rank the top 5 most severe instances of political 
            unrest based on these articles. For each, explain what happened, where, when, 
            and why it's significant. Include details about casualties, scale, and impact.""",
            
            'causes': """What are the primary causes and triggers of political unrest 
            mentioned in these articles? Categorize them (economic, political, social, etc.) 
            and provide specific examples from different countries.""",
            
            'government_response': """How are governments responding to political unrest 
            according to these articles? What patterns emerge in terms of suppression, 
            negotiation, or reform? Provide specific examples.""",
            
            'actors': """Who are the key actors and groups involved in political unrest 
            across these articles? This includes protest movements, opposition groups, 
            and government entities. Provide specific names and their roles.""",
        }
        
        # Execute queries
        for query_name, query_text in queries.items():
            print(f"\n🔍 Analyzing: {query_name.replace('_', ' ').title()}...")
            response = self.query_engine.query(query_text)
            analyses[query_name] = str(response)
            print(f"   ✓ Completed")
        
        return analyses
    
    def query_specific_topics(self, custom_queries: List[str]) -> Dict[str, str]:
        """Run custom queries on the index."""
        results = {}
        
        print("\n" + "="*80)
        print("🎯 CUSTOM QUERY ANALYSIS")
        print("="*80)
        
        for i, query in enumerate(custom_queries, 1):
            print(f"\n📌 Query {i}: {query}")
            response = self.query_engine.query(query)
            results[f"query_{i}"] = str(response)
            print(f"   ✓ Completed")
        
        return results
    
    def find_related_articles(self, topic: str, top_k: int = 5) -> List[Dict]:
        """Find articles most relevant to a specific topic."""
        print(f"\n🔎 Finding articles related to: '{topic}'")
        
        retriever = self.index.as_retriever(similarity_top_k=top_k)
        nodes = retriever.retrieve(topic)
        
        articles = []
        for node in nodes:
            article = {
                'score': node.score,
                'title': node.metadata.get('title', 'N/A'),
                'entity': node.metadata.get('entity', 'N/A'),
                'date': node.metadata.get('date', 'N/A'),
                'url': node.metadata.get('url', 'N/A'),
                'excerpt': node.text[:300] + "..."
            }
            articles.append(article)
        
        return articles
    
    def generate_report(self, analyses: Dict[str, Any], output_path: str = "unrest_analysis_report.json"):
        """Generate and save comprehensive report."""
        print(f"\n📊 Generating comprehensive report...")
        
        report = {
            'generated_at': datetime.now().isoformat(),
            'llm_model': 'Ollama (llama3.2)' if self.use_local_llm else 'OpenAI GPT-4',
            'analyses': analyses
        }
        
        # Save as JSON
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        print(f"   ✓ Report saved to {output_path}")
        
        # Also create a readable text version
        text_output_path = output_path.replace('.json', '.txt')
        with open(text_output_path, 'w', encoding='utf-8') as f:
            f.write("="*80 + "\n")
            f.write("POLITICAL UNREST ANALYSIS REPORT\n")
            f.write("="*80 + "\n\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"LLM Model: {'Ollama (llama3.2)' if self.use_local_llm else 'OpenAI GPT-4'}\n\n")
            
            for section, content in analyses.items():
                f.write("="*80 + "\n")
                f.write(f"{section.replace('_', ' ').upper()}\n")
                f.write("="*80 + "\n\n")
                f.write(content + "\n\n")
        
        print(f"   ✓ Text report saved to {text_output_path}")
        
        return report


def main():
    """Main execution function."""
    print("="*80)
    print("🚀 ADVANCED POLITICAL UNREST ANALYSIS WITH LLAMAINDEX")
    print("="*80)
    
    # Configuration
    PARQUET_PATH = "DS_Academy___Country_News_2025.parquet"
    SAMPLE_SIZE = 5000  # Use subset for faster processing, set to None for all articles
    USE_LOCAL_LLM = True  # Set to False to use OpenAI (requires API key)
    FORCE_REBUILD = False  # Set to True to rebuild index from scratch
    
    # Check if file exists
    if not Path(PARQUET_PATH).exists():
        print(f"❌ Error: File {PARQUET_PATH} not found!")
        return
    
    # Initialize analyzer
    analyzer = PoliticalUnrestAnalyzer(
        use_local_llm=USE_LOCAL_LLM,
        persist_dir="./storage"
    )
    
    # Load and preprocess data
    df = analyzer.load_news_data(PARQUET_PATH, sample_size=SAMPLE_SIZE)
    df = analyzer.preprocess_data(df)
    
    # Create documents
    documents = analyzer.create_documents(df)
    
    # Build index
    analyzer.build_index(documents, force_rebuild=FORCE_REBUILD)
    
    # Perform analysis
    print("\n" + "="*80)
    print("🔬 Starting LLM-Powered Analysis...")
    print("="*80)
    
    analyses = analyzer.analyze_political_unrest()
    
    # Custom queries
    custom_queries = [
        "What role does social media play in organizing protests based on these articles?",
        "Are there any examples of successful resolution or de-escalation of political unrest?",
        "What economic factors are driving political instability across different regions?",
    ]
    
    custom_results = analyzer.query_specific_topics(custom_queries)
    analyses.update(custom_results)
    
    # Find specific examples
    print("\n" + "="*80)
    print("📚 FINDING SPECIFIC EXAMPLES")
    print("="*80)
    
    topics = [
        "violent protests and casualties",
        "government crackdown on opposition",
        "peaceful demonstrations"
    ]
    
    for topic in topics:
        articles = analyzer.find_related_articles(topic, top_k=3)
        print(f"\n🔍 Top articles about '{topic}':")
        for i, article in enumerate(articles, 1):
            print(f"\n   {i}. {article['title']}")
            print(f"      Entity: {article['entity']} | Date: {article['date']}")
            print(f"      Relevance Score: {article['score']:.3f}")
    
    # Generate report
    analyzer.generate_report(analyses)
    
    print("\n" + "="*80)
    print("✅ ANALYSIS COMPLETE!")
    print("="*80)
    print("\n📁 Output Files:")
    print("   - unrest_analysis_report.json (detailed JSON)")
    print("   - unrest_analysis_report.txt (readable text)")
    print("   - ./storage/ (persisted index for future use)")
    print("\n💡 Tip: The index is saved. Next time, analysis will be much faster!")
    

if __name__ == "__main__":
    main()
