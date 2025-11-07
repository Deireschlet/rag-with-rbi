"""
DEMO: Political Unrest Analysis System
This script demonstrates the capabilities of the analysis system.
"""

import pandas as pd
from pathlib import Path
import json


def display_banner():
    """Display welcome banner."""
    print("""
╔══════════════════════════════════════════════════════════════════════════════╗
║                                                                              ║
║              🔥 POLITICAL UNREST ANALYSIS SYSTEM - DEMO 🔥                   ║
║                                                                              ║
║  Advanced AI-powered analysis of political unrest from news articles        ║
║  Using LlamaIndex, statistical methods, and machine learning                ║
║                                                                              ║
╚══════════════════════════════════════════════════════════════════════════════╝
    """)


def show_system_overview():
    """Show system capabilities."""
    print("\n" + "="*80)
    print("SYSTEM CAPABILITIES")
    print("="*80 + "\n")
    
    print("📊 THREE LEVELS OF ANALYSIS:\n")
    
    print("1. BASIC STATISTICAL ANALYSIS (main.py)")
    print("   ✓ Keyword-based metrics")
    print("   ✓ Political unrest scoring")
    print("   ✓ Protest, violence, and sentiment detection")
    print("   ✓ No API key required")
    print("   ✓ Output: CSV with article-level metrics\n")
    
    print("2. ADVANCED VISUALIZATION (visualization_analysis.py)")
    print("   ✓ Temporal trend analysis")
    print("   ✓ Country/entity rankings")
    print("   ✓ Category breakdowns (5 unrest types)")
    print("   ✓ Hotspot identification")
    print("   ✓ 5 publication-ready charts")
    print("   ✓ No API key required")
    print("   ✓ Output: Statistical report + PNG visualizations\n")
    
    print("3. AI-POWERED DEEP ANALYSIS (advanced_analysis.py)")
    print("   ✓ LLM-powered semantic analysis")
    print("   ✓ Document indexing with vector embeddings")
    print("   ✓ Natural language querying")
    print("   ✓ Trend and pattern detection")
    print("   ✓ Causal analysis")
    print("   ✓ Entity and actor identification")
    print("   ✓ Custom question answering")
    print("   ✓ Requires: OpenAI API key OR Ollama (local)")
    print("   ✓ Output: Comprehensive narrative report\n")


def show_sample_results():
    """Show sample analysis results."""
    print("\n" + "="*80)
    print("SAMPLE RESULTS FROM ANALYSIS")
    print("="*80 + "\n")
    
    # Check if results exist
    if Path("news_analysis_results.csv").exists():
        df = pd.read_csv("news_analysis_results.csv")
        
        print(f"📈 DATASET OVERVIEW:")
        print(f"   Total Articles: {len(df):,}")
        print(f"   Date Range: {df['load_date'].min()} to {df['load_date'].max()}")
        print(f"   Countries/Entities: {df['entity_of_interest'].nunique()}")
        print()
        
        print(f"🔥 UNREST METRICS:")
        print(f"   Average Unrest Score: {df['unrest_score'].mean():.2f}")
        print(f"   Median Unrest Score: {df['unrest_score'].median():.2f}")
        print(f"   Highest Unrest Score: {df['unrest_score'].max():.2f}")
        print(f"   Total Protest Mentions: {df['protest_mentions'].sum():,}")
        print(f"   Total Violence Mentions: {df['violence_mentions'].sum():,}")
        print()
        
        print(f"🎯 TOP 5 MOST CRITICAL ARTICLES:")
        top_articles = df.nlargest(5, 'unrest_score')
        for idx, row in enumerate(top_articles.itertuples(), 1):
            print(f"\n   {idx}. {row.title[:80]}...")
            print(f"      Unrest Score: {row.unrest_score:.1f}")
            print(f"      Country: {row.entity_of_interest}")
            print(f"      Date: {row.load_date}")
            print(f"      Protests: {row.protest_mentions}, Violence: {row.violence_mentions}")
    else:
        print("⚠️  Run main.py first to generate results")


def show_available_queries():
    """Show example queries for AI analysis."""
    print("\n" + "="*80)
    print("EXAMPLE AI QUERIES")
    print("="*80 + "\n")
    
    queries = [
        "What are the main causes of political unrest in 2024-2025?",
        "Which countries experienced the most severe protests?",
        "How did governments respond to demonstrations?",
        "What role did economic factors play in political instability?",
        "Are there patterns in how protests escalate to violence?",
        "What were the most significant political events?",
        "Which opposition groups were most active?",
        "What are the emerging trends in political activism?",
    ]
    
    print("The AI analysis system can answer questions like:\n")
    for i, query in enumerate(queries, 1):
        print(f"   {i}. {query}")
    
    print("\n💡 You can add custom queries in advanced_analysis.py")


def show_quick_start():
    """Show quick start guide."""
    print("\n" + "="*80)
    print("QUICK START GUIDE")
    print("="*80 + "\n")
    
    print("🚀 RUN THE COMPLETE ANALYSIS:\n")
    
    print("Option 1: Run Everything (No API key needed)")
    print("   python run_complete_analysis.py")
    print("   ↳ Runs basic + visualization analysis\n")
    
    print("Option 2: Step by Step")
    print("   python main.py")
    print("   ↳ Basic statistical analysis (1-2 minutes)")
    print()
    print("   python visualization_analysis.py")
    print("   ↳ Creates charts and reports (30 seconds)")
    print()
    print("   python advanced_analysis.py")
    print("   ↳ AI-powered deep analysis (5-10 minutes)")
    print("   ⚠️  Requires OpenAI API key or Ollama\n")
    
    print("🔑 SETUP FOR AI ANALYSIS:\n")
    
    print("Option A: OpenAI (Cloud)")
    print("   1. Get API key from https://platform.openai.com/")
    print("   2. Copy .env.example to .env")
    print("   3. Add your API key to .env")
    print("   4. Run: python advanced_analysis.py\n")
    
    print("Option B: Ollama (Local, Free)")
    print("   1. Install: brew install ollama")
    print("   2. Start service: ollama serve")
    print("   3. Pull model: ollama pull llama3.2")
    print("   4. Edit advanced_analysis.py: USE_LOCAL_LLM = True")
    print("   5. Run: python advanced_analysis.py\n")


def show_output_files():
    """Show what files are generated."""
    print("\n" + "="*80)
    print("OUTPUT FILES")
    print("="*80 + "\n")
    
    files = {
        "news_analysis_results.csv": ("Basic analysis", "60K+ articles with metrics"),
        "news_analysis_results.parquet": ("Basic analysis", "Same as CSV, more efficient"),
        "statistical_report.txt": ("Statistical analysis", "Detailed text report"),
        "visualizations/": ("Visualizations", "5 PNG charts"),
        "unrest_analysis_report.txt": ("AI analysis", "Narrative insights"),
        "unrest_analysis_report.json": ("AI analysis", "Structured data"),
        "storage/": ("AI analysis", "Vector index cache"),
    }
    
    for filename, (source, description) in files.items():
        path = Path(filename)
        status = "✓" if path.exists() else "○"
        print(f"   {status} {filename:40} [{source}]")
        print(f"      {description}")
        print()


def main():
    """Main demo function."""
    display_banner()
    show_system_overview()
    show_sample_results()
    show_available_queries()
    show_quick_start()
    show_output_files()
    
    print("\n" + "="*80)
    print("NEXT STEPS")
    print("="*80 + "\n")
    
    print("1. 📊 View current results:")
    print("   - Open statistical_report.txt")
    print("   - Browse visualizations/ folder")
    print("   - Explore news_analysis_results.csv\n")
    
    print("2. 🤖 Try AI analysis (optional):")
    print("   - Set up OpenAI API key OR install Ollama")
    print("   - Run: python advanced_analysis.py\n")
    
    print("3. 📖 Read full documentation:")
    print("   - Open README_ANALYSIS.md\n")
    
    print("4. 🔬 Customize the analysis:")
    print("   - Edit keyword lists in main.py")
    print("   - Add custom queries in advanced_analysis.py")
    print("   - Modify visualizations in visualization_analysis.py\n")
    
    print("="*80)
    print("Thank you for using the Political Unrest Analysis System! 🙏")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
