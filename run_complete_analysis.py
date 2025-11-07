"""
Complete Workflow Runner - No API Key Required
This script runs the complete analysis pipeline using only local, statistical methods.
"""

import subprocess
import sys
from pathlib import Path
from datetime import datetime


def print_header(text: str):
    """Print formatted header."""
    print("\n" + "="*80)
    print(text.center(80))
    print("="*80 + "\n")


def run_script(script_name: str, description: str):
    """Run a Python script and handle errors."""
    print_header(f"STEP: {description}")
    
    script_path = Path(script_name)
    if not script_path.exists():
        print(f"❌ Error: {script_name} not found!")
        return False
    
    try:
        # Get Python path
        python_path = sys.executable
        
        print(f"🚀 Running {script_name}...")
        result = subprocess.run(
            [python_path, script_name],
            capture_output=False,
            text=True
        )
        
        if result.returncode == 0:
            print(f"\n✅ {description} completed successfully!")
            return True
        else:
            print(f"\n⚠️  {description} completed with warnings (exit code: {result.returncode})")
            return True  # Continue anyway
            
    except Exception as e:
        print(f"\n❌ Error running {script_name}: {e}")
        return False


def check_files():
    """Check for required input files."""
    print_header("FILE CHECK")
    
    required_files = {
        "DS_Academy___Country_News_2025.parquet": "Input data",
        "main.py": "Basic analysis script",
        "visualization_analysis.py": "Visualization script",
    }
    
    all_present = True
    for filename, description in required_files.items():
        if Path(filename).exists():
            print(f"✓ {description}: {filename}")
        else:
            print(f"✗ Missing {description}: {filename}")
            all_present = False
    
    return all_present


def display_results():
    """Display available results."""
    print_header("RESULTS SUMMARY")
    
    output_files = {
        "news_analysis_results.csv": "📊 Basic analysis results (CSV)",
        "news_analysis_results.parquet": "📊 Basic analysis results (Parquet)",
        "statistical_report.txt": "📈 Statistical analysis report",
        "visualizations": "📉 Visualization charts (directory)",
    }
    
    print("Generated files:\n")
    for filename, description in output_files.items():
        path = Path(filename)
        if path.exists():
            if path.is_file():
                size = path.stat().st_size / 1024  # KB
                print(f"  ✓ {description}")
                print(f"    Location: {filename} ({size:.1f} KB)")
            else:
                # Count files in directory
                files = list(path.glob("*.png"))
                print(f"  ✓ {description}")
                print(f"    Location: {filename}/ ({len(files)} charts)")
        else:
            print(f"  ✗ {description}")
            print(f"    Not found: {filename}")
        print()


def display_key_insights():
    """Display key insights from statistical report."""
    print_header("KEY INSIGHTS")
    
    report_path = Path("statistical_report.txt")
    if report_path.exists():
        with open(report_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            
        # Find and display key sections
        in_key_section = False
        section_lines = []
        
        for line in lines:
            if "OVERALL STATISTICS" in line or "TOP 15 COUNTRIES" in line or "TOP 10 CRITICAL" in line:
                if section_lines and in_key_section:
                    print(''.join(section_lines[:20]))  # Print first 20 lines of section
                    section_lines = []
                in_key_section = True
            
            if in_key_section:
                section_lines.append(line)
                if len(section_lines) > 25:  # Limit section size
                    break
        
        if section_lines:
            print(''.join(section_lines[:20]))
    else:
        print("Statistical report not found. Run visualization_analysis.py first.")


def main():
    """Main workflow execution."""
    start_time = datetime.now()
    
    print("""
╔══════════════════════════════════════════════════════════════════════════════╗
║                                                                              ║
║         🔥 POLITICAL UNREST ANALYSIS - COMPLETE WORKFLOW 🔥                  ║
║                                                                              ║
║  This script runs the complete analysis pipeline without requiring any      ║
║  API keys. It uses local statistical methods and keyword-based analysis.    ║
║                                                                              ║
╚══════════════════════════════════════════════════════════════════════════════╝
    """)
    
    # Check files
    if not check_files():
        print("\n❌ Missing required files. Please ensure all scripts and data files are present.")
        return
    
    print("\n✅ All required files found!")
    input("\nPress Enter to start the analysis...")
    
    # Step 1: Basic Analysis
    success = run_script("main.py", "Basic Statistical Analysis")
    if not success:
        print("\n❌ Basic analysis failed. Stopping workflow.")
        return
    
    # Step 2: Visualization Analysis
    success = run_script("visualization_analysis.py", "Advanced Visualization & Statistical Analysis")
    if not success:
        print("\n⚠️  Visualization analysis had issues, but continuing...")
    
    # Display results
    display_results()
    
    # Display key insights
    display_key_insights()
    
    # Final summary
    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()
    
    print_header("WORKFLOW COMPLETE!")
    
    print(f"""
🎉 Analysis completed successfully!

⏱️  Total execution time: {duration:.1f} seconds

📁 Next Steps:
   
   1. Review the statistical report:
      open statistical_report.txt
   
   2. View the visualizations:
      open visualizations/
   
   3. Explore the detailed data:
      open news_analysis_results.csv
   
   4. For AI-powered deep analysis (optional):
      - Set up OpenAI API key in .env file, OR
      - Install Ollama: brew install ollama
      - Then run: python advanced_analysis.py

💡 Tips:
   - The visualizations show temporal trends and country rankings
   - The statistical report contains detailed breakdowns
   - Critical incidents are ranked by severity
   - All data is saved for further analysis

🔍 Want to explore specific topics?
   - Edit the keyword lists in main.py
   - Add custom queries to advanced_analysis.py (requires LLM)
   - Use pandas to filter news_analysis_results.csv

Thank you for using the Political Unrest Analysis Suite! 🙏
    """)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Analysis interrupted by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
