"""
Statistical Analysis and Visualization for Political Unrest
Complements the LlamaIndex analysis with quantitative metrics and visualizations.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from pathlib import Path
from collections import Counter
import json

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 8)


class UnrestStatisticalAnalyzer:
    """Statistical analysis and visualization of political unrest metrics."""
    
    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.unrest_keywords = {
            'protest': ['protest', 'demonstration', 'rally', 'march'],
            'violence': ['violence', 'clash', 'attack', 'riot', 'shooting'],
            'government_action': ['crackdown', 'arrest', 'police', 'military'],
            'instability': ['crisis', 'instability', 'chaos', 'unrest', 'turmoil'],
            'opposition': ['opposition', 'dissent', 'rebel', 'activist']
        }
    
    def calculate_unrest_metrics(self):
        """Calculate comprehensive unrest metrics for each article."""
        print("\n📊 Calculating statistical metrics...")
        
        for category, keywords in self.unrest_keywords.items():
            self.df[f'{category}_score'] = self.df['text'].apply(
                lambda x: sum(str(x).lower().count(kw) for kw in keywords) if pd.notna(x) else 0
            )
        
        # Overall unrest score (weighted)
        self.df['overall_unrest'] = (
            self.df['protest_score'] * 2 +
            self.df['violence_score'] * 3 +
            self.df['government_action_score'] * 1.5 +
            self.df['instability_score'] * 2.5 +
            self.df['opposition_score'] * 1
        )
        
        # Categorize severity
        self.df['severity'] = pd.cut(
            self.df['overall_unrest'],
            bins=[0, 5, 15, 30, float('inf')],
            labels=['Low', 'Medium', 'High', 'Critical']
        )
        
        print(f"   ✓ Calculated {len(self.unrest_keywords)} category scores")
    
    def temporal_analysis(self):
        """Analyze trends over time."""
        print("\n📅 Performing temporal analysis...")
        
        if 'load_date' not in self.df.columns:
            print("   ⚠️  No date column found, skipping temporal analysis")
            return None
        
        # Convert to datetime
        self.df['load_date'] = pd.to_datetime(self.df['load_date'])
        
        # Group by date
        daily_stats = self.df.groupby(self.df['load_date'].dt.date).agg({
            'overall_unrest': 'mean',
            'protest_score': 'sum',
            'violence_score': 'sum',
            'entity_of_interest': 'count'
        }).rename(columns={'entity_of_interest': 'article_count'})
        
        print(f"   ✓ Analyzed {len(daily_stats)} days of data")
        return daily_stats
    
    def entity_analysis(self):
        """Analyze by country/entity."""
        print("\n🌍 Analyzing by country/entity...")
        
        if 'entity_of_interest' not in self.df.columns:
            print("   ⚠️  No entity column found")
            return None
        
        entity_stats = self.df.groupby('entity_of_interest').agg({
            'overall_unrest': ['mean', 'max', 'sum'],
            'protest_score': 'sum',
            'violence_score': 'sum',
            'title': 'count'
        }).round(2)
        
        entity_stats.columns = ['avg_unrest', 'max_unrest', 'total_unrest', 
                               'total_protests', 'total_violence', 'article_count']
        entity_stats = entity_stats.sort_values('total_unrest', ascending=False)
        
        print(f"   ✓ Analyzed {len(entity_stats)} entities")
        return entity_stats
    
    def identify_hotspots(self, top_n: int = 10):
        """Identify political unrest hotspots."""
        print(f"\n🔥 Identifying top {top_n} hotspots...")
        
        hotspots = self.df.nlargest(top_n, 'overall_unrest')[
            ['title', 'entity_of_interest', 'load_date', 'overall_unrest', 
             'severity', 'protest_score', 'violence_score']
        ].copy()
        
        print(f"   ✓ Identified {len(hotspots)} critical incidents")
        return hotspots
    
    def create_visualizations(self, output_dir: str = "./visualizations"):
        """Create comprehensive visualizations."""
        print("\n📈 Creating visualizations...")
        Path(output_dir).mkdir(exist_ok=True)
        
        # 1. Overall Severity Distribution
        plt.figure(figsize=(10, 6))
        severity_counts = self.df['severity'].value_counts()
        colors = ['green', 'yellow', 'orange', 'red']
        plt.bar(severity_counts.index, severity_counts.values, color=colors)
        plt.title('Distribution of Political Unrest Severity', fontsize=16, fontweight='bold')
        plt.xlabel('Severity Level')
        plt.ylabel('Number of Articles')
        for i, v in enumerate(severity_counts.values):
            plt.text(i, v + 100, str(v), ha='center', fontweight='bold')
        plt.tight_layout()
        plt.savefig(f"{output_dir}/severity_distribution.png", dpi=300, bbox_inches='tight')
        plt.close()
        print(f"   ✓ Saved severity distribution")
        
        # 2. Category Scores Heatmap
        fig, ax = plt.subplots(figsize=(12, 8))
        category_cols = [col for col in self.df.columns if col.endswith('_score') and col != 'overall_unrest']
        
        if 'entity_of_interest' in self.df.columns:
            # Top 15 entities by total unrest
            top_entities = self.df.groupby('entity_of_interest')['overall_unrest'].sum().nlargest(15).index
            heatmap_data = self.df[self.df['entity_of_interest'].isin(top_entities)].groupby('entity_of_interest')[category_cols].mean()
            
            sns.heatmap(heatmap_data, annot=True, fmt='.1f', cmap='YlOrRd', ax=ax, cbar_kws={'label': 'Average Score'})
            ax.set_title('Political Unrest Categories by Country (Top 15)', fontsize=16, fontweight='bold')
            ax.set_xlabel('Unrest Category')
            ax.set_ylabel('Country/Entity')
            plt.tight_layout()
            plt.savefig(f"{output_dir}/category_heatmap.png", dpi=300, bbox_inches='tight')
            plt.close()
            print(f"   ✓ Saved category heatmap")
        
        # 3. Top Countries by Unrest
        if 'entity_of_interest' in self.df.columns:
            fig, ax = plt.subplots(figsize=(12, 8))
            top_entities = self.df.groupby('entity_of_interest')['overall_unrest'].sum().nlargest(15)
            top_entities.plot(kind='barh', color='crimson', ax=ax)
            ax.set_title('Top 15 Countries by Total Unrest Score', fontsize=16, fontweight='bold')
            ax.set_xlabel('Total Unrest Score')
            ax.set_ylabel('Country/Entity')
            plt.tight_layout()
            plt.savefig(f"{output_dir}/top_countries.png", dpi=300, bbox_inches='tight')
            plt.close()
            print(f"   ✓ Saved top countries chart")
        
        # 4. Temporal Trend
        if 'load_date' in self.df.columns:
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
            
            daily_data = self.df.groupby(self.df['load_date'].dt.date)['overall_unrest'].agg(['mean', 'sum'])
            
            ax1.plot(daily_data.index, daily_data['mean'], color='darkred', linewidth=2)
            ax1.fill_between(daily_data.index, daily_data['mean'], alpha=0.3, color='red')
            ax1.set_title('Average Daily Unrest Score Over Time', fontsize=14, fontweight='bold')
            ax1.set_ylabel('Average Unrest Score')
            ax1.grid(True, alpha=0.3)
            
            ax2.bar(daily_data.index, daily_data['sum'], color='orange', alpha=0.7)
            ax2.set_title('Total Daily Unrest Score Over Time', fontsize=14, fontweight='bold')
            ax2.set_xlabel('Date')
            ax2.set_ylabel('Total Unrest Score')
            ax2.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(f"{output_dir}/temporal_trends.png", dpi=300, bbox_inches='tight')
            plt.close()
            print(f"   ✓ Saved temporal trends")
        
        # 5. Category Comparison
        fig, ax = plt.subplots(figsize=(12, 6))
        category_totals = self.df[category_cols].sum().sort_values(ascending=False)
        category_totals.plot(kind='bar', color='steelblue', ax=ax)
        ax.set_title('Total Mentions by Unrest Category', fontsize=16, fontweight='bold')
        ax.set_xlabel('Category')
        ax.set_ylabel('Total Mentions')
        ax.set_xticklabels([col.replace('_score', '').replace('_', ' ').title() for col in category_totals.index], rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(f"{output_dir}/category_comparison.png", dpi=300, bbox_inches='tight')
        plt.close()
        print(f"   ✓ Saved category comparison")
        
        print(f"\n   ✅ All visualizations saved to {output_dir}/")
    
    def generate_statistical_report(self, entity_stats, hotspots, output_path: str = "statistical_report.txt"):
        """Generate detailed statistical report."""
        print(f"\n📝 Generating statistical report...")
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("="*80 + "\n")
            f.write("POLITICAL UNREST - STATISTICAL ANALYSIS REPORT\n")
            f.write("="*80 + "\n\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Total Articles Analyzed: {len(self.df):,}\n\n")
            
            # Overall statistics
            f.write("="*80 + "\n")
            f.write("OVERALL STATISTICS\n")
            f.write("="*80 + "\n\n")
            f.write(f"Average Unrest Score: {self.df['overall_unrest'].mean():.2f}\n")
            f.write(f"Median Unrest Score: {self.df['overall_unrest'].median():.2f}\n")
            f.write(f"Max Unrest Score: {self.df['overall_unrest'].max():.2f}\n")
            f.write(f"Std Deviation: {self.df['overall_unrest'].std():.2f}\n\n")
            
            # Severity breakdown
            f.write("Severity Distribution:\n")
            for severity, count in self.df['severity'].value_counts().sort_index().items():
                percentage = (count / len(self.df)) * 100
                f.write(f"  {severity}: {count:,} articles ({percentage:.1f}%)\n")
            f.write("\n")
            
            # Top countries
            if entity_stats is not None:
                f.write("="*80 + "\n")
                f.write("TOP 15 COUNTRIES BY TOTAL UNREST\n")
                f.write("="*80 + "\n\n")
                f.write(f"{'Country':<30} {'Avg Score':<12} {'Max Score':<12} {'Articles':<10}\n")
                f.write("-"*80 + "\n")
                for entity, row in entity_stats.head(15).iterrows():
                    f.write(f"{entity:<30} {row['avg_unrest']:<12.2f} {row['max_unrest']:<12.2f} {int(row['article_count']):<10}\n")
                f.write("\n")
            
            # Critical incidents
            f.write("="*80 + "\n")
            f.write("TOP 10 CRITICAL INCIDENTS\n")
            f.write("="*80 + "\n\n")
            for idx, row in hotspots.iterrows():
                f.write(f"Incident #{idx}\n")
                f.write(f"  Title: {row['title']}\n")
                f.write(f"  Country: {row['entity_of_interest']}\n")
                f.write(f"  Date: {row['load_date']}\n")
                f.write(f"  Unrest Score: {row['overall_unrest']:.1f} ({row['severity']})\n")
                f.write(f"  Protest Mentions: {row['protest_score']}, Violence Mentions: {row['violence_score']}\n")
                f.write("\n")
            
            # Category analysis
            f.write("="*80 + "\n")
            f.write("CATEGORY ANALYSIS\n")
            f.write("="*80 + "\n\n")
            category_cols = [col for col in self.df.columns if col.endswith('_score') and col != 'overall_unrest']
            for col in category_cols:
                total = self.df[col].sum()
                avg = self.df[col].mean()
                category_name = col.replace('_score', '').replace('_', ' ').title()
                f.write(f"{category_name}:\n")
                f.write(f"  Total Mentions: {int(total):,}\n")
                f.write(f"  Average per Article: {avg:.2f}\n")
                f.write(f"  Articles with Mentions: {(self.df[col] > 0).sum():,}\n\n")
        
        print(f"   ✓ Statistical report saved to {output_path}")


def main():
    """Main execution for statistical analysis."""
    print("="*80)
    print("📊 STATISTICAL ANALYSIS & VISUALIZATION")
    print("="*80)
    
    # Load data with metrics from main.py analysis
    csv_path = "news_analysis_results.csv"
    parquet_path = "DS_Academy___Country_News_2025.parquet"
    
    if Path(csv_path).exists():
        print(f"\n📂 Loading analyzed data from {csv_path}...")
        df = pd.read_csv(csv_path)
    elif Path(parquet_path).exists():
        print(f"\n📂 Loading raw data from {parquet_path}...")
        df = pd.read_parquet(parquet_path)
    else:
        print("❌ No data file found!")
        return
    
    print(f"   ✓ Loaded {len(df)} articles")
    
    # Initialize analyzer
    analyzer = UnrestStatisticalAnalyzer(df)
    
    # Calculate metrics
    analyzer.calculate_unrest_metrics()
    
    # Perform analyses
    daily_stats = analyzer.temporal_analysis()
    entity_stats = analyzer.entity_analysis()
    hotspots = analyzer.identify_hotspots(top_n=10)
    
    # Display key findings
    print("\n" + "="*80)
    print("🔍 KEY FINDINGS")
    print("="*80)
    
    print(f"\n📈 Overall Statistics:")
    print(f"   Average Unrest Score: {df['overall_unrest'].mean():.2f}")
    print(f"   Highest Unrest Score: {df['overall_unrest'].max():.2f}")
    
    print(f"\n🚨 Severity Distribution:")
    for severity, count in df['severity'].value_counts().sort_index().items():
        percentage = (count / len(df)) * 100
        print(f"   {severity}: {count:,} articles ({percentage:.1f}%)")
    
    if entity_stats is not None:
        print(f"\n🌍 Top 5 Countries by Total Unrest:")
        for entity, row in entity_stats.head(5).iterrows():
            print(f"   {entity}: {row['total_unrest']:.1f} (across {int(row['article_count'])} articles)")
    
    # Create visualizations
    analyzer.create_visualizations()
    
    # Generate report
    analyzer.generate_statistical_report(entity_stats, hotspots)
    
    print("\n" + "="*80)
    print("✅ STATISTICAL ANALYSIS COMPLETE!")
    print("="*80)
    print("\n📁 Output Files:")
    print("   - statistical_report.txt")
    print("   - visualizations/*.png (5 charts)")


if __name__ == "__main__":
    main()
