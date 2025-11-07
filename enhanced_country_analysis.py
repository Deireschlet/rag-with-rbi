"""
Enhanced Political Unrest Analysis with Country Extraction
Fixes the issue where 'entity_of_interest' contains topics, not countries.
Extracts actual country names from article text.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from pathlib import Path
from collections import Counter
import re

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 8)


# Comprehensive list of countries and territories
COUNTRIES = {
    # Major countries
    'United States', 'USA', 'US', 'America', 'American',
    'China', 'Chinese',
    'Russia', 'Russian', 'Moscow',
    'India', 'Indian',
    'United Kingdom', 'UK', 'Britain', 'British',
    'Germany', 'German', 'Berlin',
    'France', 'French', 'Paris',
    'Italy', 'Italian', 'Rome',
    'Spain', 'Spanish', 'Madrid',
    'Canada', 'Canadian',
    'Australia', 'Australian',
    'Japan', 'Japanese', 'Tokyo',
    'South Korea', 'Korea', 'Korean', 'Seoul',
    'Brazil', 'Brazilian',
    'Mexico', 'Mexican',
    'Argentina', 'Argentine',
    
    # Middle East
    'Israel', 'Israeli', 'Palestine', 'Palestinian', 'Gaza', 
    'Iran', 'Iranian', 'Tehran',
    'Saudi Arabia', 'Saudi',
    'Turkey', 'Turkish', 'Ankara',
    'Egypt', 'Egyptian', 'Cairo',
    'Syria', 'Syrian', 'Damascus',
    'Lebanon', 'Lebanese', 'Beirut',
    'Jordan', 'Jordanian',
    'Iraq', 'Iraqi', 'Baghdad',
    'Yemen', 'Yemeni',
    'UAE', 'Dubai',
    
    # Europe
    'Ukraine', 'Ukrainian', 'Kyiv', 'Kiev',
    'Poland', 'Polish', 'Warsaw',
    'Netherlands', 'Dutch', 'Amsterdam',
    'Belgium', 'Belgian', 'Brussels',
    'Greece', 'Greek', 'Athens',
    'Portugal', 'Portuguese', 'Lisbon',
    'Sweden', 'Swedish', 'Stockholm',
    'Norway', 'Norwegian', 'Oslo',
    'Finland', 'Finnish', 'Helsinki',
    'Denmark', 'Danish', 'Copenhagen',
    'Austria', 'Austrian', 'Vienna',
    'Switzerland', 'Swiss',
    'Ireland', 'Irish', 'Dublin',
    'Czech Republic', 'Czech', 'Prague',
    'Hungary', 'Hungarian', 'Budapest',
    'Romania', 'Romanian', 'Bucharest',
    
    # Africa
    'South Africa', 'Nigerian', 'Nigeria',
    'Kenya', 'Kenyan',
    'Ethiopia', 'Ethiopian',
    'Morocco', 'Moroccan',
    'Algeria', 'Algerian',
    'Tunisia', 'Tunisian',
    'Libya', 'Libyan',
    'Sudan', 'Sudanese',
    'Ghana', 'Ghanaian',
    'Zimbabwe', 'Zimbabwean',
    
    # Asia
    'Pakistan', 'Pakistani',
    'Bangladesh', 'Bangladeshi',
    'Afghanistan', 'Afghan', 'Kabul',
    'Myanmar', 'Burma', 'Burmese',
    'Thailand', 'Thai', 'Bangkok',
    'Vietnam', 'Vietnamese',
    'Indonesia', 'Indonesian',
    'Malaysia', 'Malaysian',
    'Philippines', 'Philippine', 'Filipino',
    'Singapore', 'Singaporean',
    'Taiwan', 'Taiwanese',
    'Hong Kong',
    'Nepal', 'Nepalese',
    'Sri Lanka',
    'Cambodia', 'Cambodian',
    
    # Latin America
    'Venezuela', 'Venezuelan', 'Caracas',
    'Colombia', 'Colombian', 'Bogota',
    'Chile', 'Chilean', 'Santiago',
    'Peru', 'Peruvian', 'Lima',
    'Ecuador', 'Ecuadorian',
    'Bolivia', 'Bolivian',
    'Nicaragua', 'Nicaraguan',
    'Cuba', 'Cuban', 'Havana',
    'Guatemala', 'Guatemalan',
    'Honduras', 'Honduran',
    
    # Former Soviet
    'Georgia', 'Georgian', 'Tbilisi',
    'Armenia', 'Armenian',
    'Azerbaijan', 'Azerbaijani', 'Baku',
    'Kazakhstan', 'Kazakh',
    'Uzbekistan', 'Uzbek',
    'Belarus', 'Belarusian', 'Minsk',
    'Kyrgyzstan', 'Kyrgyz',
    'Moldova', 'Moldovan',
    
    # Balkans
    'Serbia', 'Serbian', 'Belgrade',
    'Croatia', 'Croatian', 'Zagreb',
    'Bosnia', 'Bosnian', 'Sarajevo',
    'Albania', 'Albanian',
    'Kosovo', 'Kosovar',
    'Macedonia', 'Macedonian',
    'Montenegro',
    'Slovenia', 'Slovenian',
}

# Normalize country names
COUNTRY_MAPPING = {
    'USA': 'United States',
    'US': 'United States', 
    'America': 'United States',
    'American': 'United States',
    'UK': 'United Kingdom',
    'Britain': 'United Kingdom',
    'British': 'United Kingdom',
    'Chinese': 'China',
    'Russian': 'Russia',
    'Indian': 'India',
    'Ukrainian': 'Ukraine',
    'Israeli': 'Israel',
    'Palestinian': 'Palestine',
    'Iranian': 'Iran',
    'Turkish': 'Turkey',
    'Moscow': 'Russia',
    'Kyiv': 'Ukraine',
    'Kiev': 'Ukraine',
    'Gaza': 'Palestine',
    'Tehran': 'Iran',
    'Tokyo': 'Japan',
    'Seoul': 'South Korea',
    'Korean': 'South Korea',
    'Beijing': 'China',
    'Paris': 'France',
    'French': 'France',
    'Berlin': 'Germany',
    'German': 'Germany',
    'Rome': 'Italy',
    'Italian': 'Italy',
    'Madrid': 'Spain',
    'Spanish': 'Spain',
    'London': 'United Kingdom',
    'Dublin': 'Ireland',
    'Warsaw': 'Poland',
    'Polish': 'Poland',
    'Afghan': 'Afghanistan',
    'Kabul': 'Afghanistan',
    'Burmese': 'Myanmar',
    'Burma': 'Myanmar',
    'Georgian': 'Georgia',
    'Tbilisi': 'Georgia',
    'Venezuelan': 'Venezuela',
    'Caracas': 'Venezuela',
    'Kyrgyz': 'Kyrgyzstan',
    'Canadian': 'Canada',
    'Australian': 'Australia',
    'Japanese': 'Japan',
    'Brazilian': 'Brazil',
    'Mexican': 'Mexico',
}


def extract_countries(text: str) -> list:
    """Extract country mentions from text."""
    if not isinstance(text, str):
        return []
    
    found_countries = set()
    text_upper = text
    
    for country in COUNTRIES:
        # Use word boundaries for better matching
        pattern = r'\b' + re.escape(country) + r'\b'
        if re.search(pattern, text_upper, re.IGNORECASE):
            # Normalize country name
            normalized = COUNTRY_MAPPING.get(country, country)
            found_countries.add(normalized)
    
    return list(found_countries)


class ImprovedUnrestAnalyzer:
    """Enhanced analyzer with country extraction."""
    
    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self.unrest_keywords = {
            'protest': ['protest', 'demonstration', 'rally', 'march'],
            'violence': ['violence', 'clash', 'attack', 'riot', 'shooting'],
            'government_action': ['crackdown', 'arrest', 'police', 'military'],
            'instability': ['crisis', 'instability', 'chaos', 'unrest', 'turmoil'],
            'opposition': ['opposition', 'dissent', 'rebel', 'activist']
        }
    
    def extract_countries_from_articles(self):
        """Extract country names from article text and titles."""
        print("\n🌍 Extracting countries from articles...")
        print("   This may take a minute...")
        
        # Combine title and text for better country detection
        self.df['combined_text'] = self.df['title'].fillna('') + ' ' + self.df['text'].fillna('')
        
        # Extract countries
        self.df['countries'] = self.df['combined_text'].apply(extract_countries)
        
        # Count articles per country
        all_countries = []
        for countries_list in self.df['countries']:
            all_countries.extend(countries_list)
        
        country_counts = Counter(all_countries)
        print(f"   ✓ Found {len(country_counts)} unique countries/regions")
        print(f"   ✓ {len(self.df[self.df['countries'].apply(len) > 0])} articles have country mentions")
        
        return country_counts
    
    def calculate_unrest_metrics(self):
        """Calculate comprehensive unrest metrics for each article."""
        print("\n📊 Calculating unrest metrics...")
        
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
        
        print(f"   ✓ Calculated metrics for {len(self.df)} articles")
    
    def analyze_by_country(self):
        """Analyze unrest by actual countries."""
        print("\n🌍 Analyzing by country...")
        
        # Explode countries (one row per country per article)
        df_exploded = self.df.explode('countries')
        df_exploded = df_exploded[df_exploded['countries'].notna()]
        
        if len(df_exploded) == 0:
            print("   ⚠️  No countries extracted")
            return None
        
        country_stats = df_exploded.groupby('countries').agg({
            'overall_unrest': ['mean', 'max', 'sum', 'count'],
            'protest_score': 'sum',
            'violence_score': 'sum',
        }).round(2)
        
        country_stats.columns = ['avg_unrest', 'max_unrest', 'total_unrest', 
                                 'article_count', 'total_protests', 'total_violence']
        country_stats = country_stats.sort_values('total_unrest', ascending=False)
        
        print(f"   ✓ Analyzed {len(country_stats)} countries")
        return country_stats
    
    def analyze_by_topic(self):
        """Analyze by topic categories."""
        print("\n📑 Analyzing by topic category...")
        
        topic_stats = self.df.groupby('entity_of_interest').agg({
            'overall_unrest': ['mean', 'max', 'sum'],
            'protest_score': 'sum',
            'violence_score': 'sum',
            'title': 'count'
        }).round(2)
        
        topic_stats.columns = ['avg_unrest', 'max_unrest', 'total_unrest',
                              'total_protests', 'total_violence', 'article_count']
        topic_stats = topic_stats.sort_values('total_unrest', ascending=False)
        
        print(f"   ✓ Analyzed {len(topic_stats)} topic categories")
        return topic_stats
    
    def create_visualizations(self, country_stats, topic_stats, output_dir: str = "./visualizations"):
        """Create enhanced visualizations."""
        print("\n📈 Creating visualizations...")
        Path(output_dir).mkdir(exist_ok=True)
        
        # 1. Top 20 Countries by Unrest
        if country_stats is not None and len(country_stats) > 0:
            plt.figure(figsize=(14, 10))
            top_countries = country_stats.head(20)
            plt.barh(range(len(top_countries)), top_countries['total_unrest'], color='crimson')
            plt.yticks(range(len(top_countries)), top_countries.index)
            plt.xlabel('Total Unrest Score', fontsize=12)
            plt.title('Top 20 Countries by Political Unrest Score', fontsize=16, fontweight='bold')
            plt.gca().invert_yaxis()
            
            # Add article counts as labels
            for i, (idx, row) in enumerate(top_countries.iterrows()):
                plt.text(row['total_unrest'], i, f"  {int(row['article_count'])} articles", 
                        va='center', fontsize=9)
            
            plt.tight_layout()
            plt.savefig(f"{output_dir}/top_countries_real.png", dpi=300, bbox_inches='tight')
            plt.close()
            print(f"   ✓ Saved top countries chart")
        
        # 2. Topic Categories
        plt.figure(figsize=(10, 6))
        topic_stats.sort_values('article_count')['article_count'].plot(kind='barh', color='steelblue')
        plt.xlabel('Number of Articles')
        plt.title('Article Distribution by Topic Category', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f"{output_dir}/topic_distribution.png", dpi=300, bbox_inches='tight')
        plt.close()
        print(f"   ✓ Saved topic distribution")
        
        # 3. Country vs Topic Unrest Comparison
        if country_stats is not None and len(country_stats) >= 10:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
            
            # Top countries
            top10_countries = country_stats.head(10)
            ax1.barh(range(len(top10_countries)), top10_countries['avg_unrest'], color='crimson', alpha=0.7)
            ax1.set_yticks(range(len(top10_countries)))
            ax1.set_yticklabels(top10_countries.index)
            ax1.set_xlabel('Average Unrest Score')
            ax1.set_title('Top 10 Countries - Avg Unrest', fontweight='bold')
            ax1.invert_yaxis()
            
            # Topics
            ax2.barh(range(len(topic_stats)), topic_stats['avg_unrest'], color='steelblue', alpha=0.7)
            ax2.set_yticks(range(len(topic_stats)))
            ax2.set_yticklabels(topic_stats.index)
            ax2.set_xlabel('Average Unrest Score')
            ax2.set_title('Topic Categories - Avg Unrest', fontweight='bold')
            ax2.invert_yaxis()
            
            plt.tight_layout()
            plt.savefig(f"{output_dir}/country_vs_topic.png", dpi=300, bbox_inches='tight')
            plt.close()
            print(f"   ✓ Saved comparison chart")
        
        print(f"\n   ✅ All visualizations saved to {output_dir}/")
    
    def generate_report(self, country_stats, topic_stats, output_path: str = "enhanced_analysis_report.txt"):
        """Generate enhanced report."""
        print(f"\n📝 Generating enhanced report...")
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("="*80 + "\n")
            f.write("ENHANCED POLITICAL UNREST ANALYSIS REPORT\n")
            f.write("="*80 + "\n\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Total Articles Analyzed: {len(self.df):,}\n\n")
            
            # Data structure explanation
            f.write("="*80 + "\n")
            f.write("DATA STRUCTURE CLARIFICATION\n")
            f.write("="*80 + "\n\n")
            f.write("The dataset contains a column 'entity_of_interest' which represents TOPIC\n")
            f.write("CATEGORIES, not country names:\n\n")
            for topic, count in self.df['entity_of_interest'].value_counts().items():
                f.write(f"  • {topic}: {count:,} articles\n")
            f.write("\nActual country names have been EXTRACTED from article text and titles.\n\n")
            
            # Overall statistics
            f.write("="*80 + "\n")
            f.write("OVERALL STATISTICS\n")
            f.write("="*80 + "\n\n")
            f.write(f"Average Unrest Score: {self.df['overall_unrest'].mean():.2f}\n")
            f.write(f"Median Unrest Score: {self.df['overall_unrest'].median():.2f}\n")
            f.write(f"Max Unrest Score: {self.df['overall_unrest'].max():.2f}\n\n")
            
            # Severity breakdown
            f.write("Severity Distribution:\n")
            for severity, count in self.df['severity'].value_counts().sort_index().items():
                percentage = (count / len(self.df)) * 100
                f.write(f"  {severity}: {count:,} articles ({percentage:.1f}%)\n")
            f.write("\n")
            
            # Topic analysis
            f.write("="*80 + "\n")
            f.write("ANALYSIS BY TOPIC CATEGORY\n")
            f.write("="*80 + "\n\n")
            f.write(f"{'Topic':<25} {'Avg Score':<12} {'Max Score':<12} {'Articles':<10}\n")
            f.write("-"*80 + "\n")
            for topic, row in topic_stats.iterrows():
                f.write(f"{topic:<25} {row['avg_unrest']:<12.2f} {row['max_unrest']:<12.2f} {int(row['article_count']):<10}\n")
            f.write("\n")
            
            # Country analysis
            if country_stats is not None and len(country_stats) > 0:
                f.write("="*80 + "\n")
                f.write("TOP 25 COUNTRIES BY TOTAL UNREST (Extracted from text)\n")
                f.write("="*80 + "\n\n")
                f.write(f"{'Country':<30} {'Avg Score':<12} {'Max Score':<12} {'Articles':<10}\n")
                f.write("-"*80 + "\n")
                for country, row in country_stats.head(25).iterrows():
                    f.write(f"{country:<30} {row['avg_unrest']:<12.2f} {row['max_unrest']:<12.2f} {int(row['article_count']):<10}\n")
                f.write("\n")
            
            # Top incidents
            f.write("="*80 + "\n")
            f.write("TOP 15 CRITICAL INCIDENTS\n")
            f.write("="*80 + "\n\n")
            hotspots = self.df.nlargest(15, 'overall_unrest')
            for idx, row in hotspots.iterrows():
                countries_str = ', '.join(row['countries'][:3]) if row['countries'] else 'Unknown'
                f.write(f"Incident #{idx}\n")
                f.write(f"  Title: {row['title']}\n")
                f.write(f"  Countries Mentioned: {countries_str}\n")
                f.write(f"  Topic Category: {row['entity_of_interest']}\n")
                f.write(f"  Date: {row['load_date']}\n")
                f.write(f"  Unrest Score: {row['overall_unrest']:.1f} ({row['severity']})\n")
                f.write(f"  Protest Mentions: {row['protest_score']}, Violence: {row['violence_score']}\n\n")
        
        print(f"   ✓ Enhanced report saved to {output_path}")


def main():
    """Main execution."""
    print("="*80)
    print("📊 ENHANCED POLITICAL UNREST ANALYSIS")
    print("   (With Country Extraction)")
    print("="*80)
    
    # Load data
    parquet_path = "DS_Academy___Country_News_2025.parquet"
    if not Path(parquet_path).exists():
        print(f"❌ Error: {parquet_path} not found!")
        return
    
    print(f"\n📂 Loading data from {parquet_path}...")
    df = pd.read_parquet(parquet_path)
    print(f"   ✓ Loaded {len(df):,} articles")
    
    # Initialize analyzer
    analyzer = ImprovedUnrestAnalyzer(df)
    
    # Extract countries
    country_counts = analyzer.extract_countries_from_articles()
    
    # Calculate metrics
    analyzer.calculate_unrest_metrics()
    
    # Analyze by country and topic
    country_stats = analyzer.analyze_by_country()
    topic_stats = analyzer.analyze_by_topic()
    
    # Display key findings
    print("\n" + "="*80)
    print("🔍 KEY FINDINGS")
    print("="*80)
    
    print(f"\n📋 TOPIC CATEGORIES (from 'entity_of_interest' column):")
    for topic, row in topic_stats.iterrows():
        print(f"   {topic}: {int(row['article_count']):,} articles, Avg Unrest: {row['avg_unrest']:.2f}")
    
    if country_stats is not None and len(country_stats) > 0:
        print(f"\n🌍 TOP 15 COUNTRIES (extracted from article text):")
        for country, row in country_stats.head(15).iterrows():
            print(f"   {country}: {int(row['article_count'])} articles, Total Unrest: {row['total_unrest']:.1f}")
    
    # Create visualizations
    analyzer.create_visualizations(country_stats, topic_stats)
    
    # Generate report
    analyzer.generate_report(country_stats, topic_stats)
    
    # Save enhanced results
    output_csv = "enhanced_analysis_results.csv"
    analyzer.df.to_csv(output_csv, index=False)
    print(f"\n📁 Enhanced results saved to: {output_csv}")
    
    print("\n" + "="*80)
    print("✅ ENHANCED ANALYSIS COMPLETE!")
    print("="*80)
    print("\n📁 Output Files:")
    print("   - enhanced_analysis_report.txt (corrected report)")
    print("   - enhanced_analysis_results.csv (with country extraction)")
    print("   - visualizations/top_countries_real.png (actual countries)")
    print("   - visualizations/topic_distribution.png")
    print("   - visualizations/country_vs_topic.png")


if __name__ == "__main__":
    main()
