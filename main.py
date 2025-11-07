import pandas as pd
import re
from collections import Counter
from pathlib import Path


def load_news_data(parquet_path: str) -> pd.DataFrame:
    """Load news articles from parquet file."""
    df = pd.read_parquet(parquet_path)
    print(f"Loaded {len(df)} articles")
    print(f"Columns: {df.columns.tolist()}")
    return df


def calculate_political_unrest_score(text: str) -> dict:
    """
    Calculate political unrest indicators based on keyword presence.
    Returns a dictionary with various metrics.
    """
    if not isinstance(text, str):
        return {
            'unrest_score': 0,
            'protest_mentions': 0,
            'violence_mentions': 0,
            'political_mentions': 0,
            'total_keywords': 0
        }
    
    text_lower = text.lower()
    
    # Define keyword categories
    protest_keywords = [
        'protest', 'demonstration', 'rally', 'march', 'strike',
        'riot', 'uprising', 'rebellion', 'dissent', 'activist'
    ]
    
    violence_keywords = [
        'violence', 'clash', 'attack', 'conflict', 'fight',
        'shooting', 'bomb', 'explosion', 'death', 'injured',
        'casualty', 'weapon', 'assault'
    ]
    
    political_keywords = [
        'government', 'minister', 'parliament', 'election',
        'president', 'prime minister', 'opposition', 'regime',
        'political', 'policy', 'legislation', 'crisis'
    ]
    
    # Count occurrences
    protest_count = sum(text_lower.count(keyword) for keyword in protest_keywords)
    violence_count = sum(text_lower.count(keyword) for keyword in violence_keywords)
    political_count = sum(text_lower.count(keyword) for keyword in political_keywords)
    
    # Calculate composite score (weighted)
    unrest_score = (protest_count * 2) + (violence_count * 3) + (political_count * 1)
    
    return {
        'unrest_score': unrest_score,
        'protest_mentions': protest_count,
        'violence_mentions': violence_count,
        'political_mentions': political_count,
        'total_keywords': protest_count + violence_count + political_count
    }


def calculate_sentiment_indicators(text: str) -> dict:
    """
    Simple sentiment indicators based on positive/negative words.
    """
    if not isinstance(text, str):
        return {'positive_words': 0, 'negative_words': 0, 'sentiment_score': 0}
    
    text_lower = text.lower()
    
    positive_words = [
        'peace', 'agreement', 'resolution', 'success', 'progress',
        'cooperation', 'stability', 'growth', 'positive', 'improve'
    ]
    
    negative_words = [
        'crisis', 'tension', 'concern', 'fear', 'threat',
        'decline', 'failure', 'problem', 'issue', 'negative',
        'unstable', 'worry'
    ]
    
    positive_count = sum(text_lower.count(word) for word in positive_words)
    negative_count = sum(text_lower.count(word) for word in negative_words)
    
    sentiment_score = positive_count - negative_count
    
    return {
        'positive_words': positive_count,
        'negative_words': negative_count,
        'sentiment_score': sentiment_score
    }


def calculate_article_metrics(df: pd.DataFrame, text_column: str = 'text') -> pd.DataFrame:
    """
    Calculate comprehensive metrics for each article.
    """
    # Check if text column exists, otherwise try common alternatives
    possible_columns = [text_column, 'content', 'article', 'body', 'description', 'summary']
    actual_column = None
    
    for col in possible_columns:
        if col in df.columns:
            actual_column = col
            break
    
    if actual_column is None:
        print(f"Warning: Could not find text column. Available columns: {df.columns.tolist()}")
        # Use the first string column found
        for col in df.columns:
            if df[col].dtype == 'object':
                actual_column = col
                print(f"Using column: {actual_column}")
                break
    
    if actual_column is None:
        raise ValueError("No suitable text column found in dataframe")
    
    print(f"Analyzing text from column: {actual_column}")
    
    # Calculate political unrest scores
    unrest_metrics = df[actual_column].apply(calculate_political_unrest_score)
    unrest_df = pd.DataFrame(unrest_metrics.tolist())
    
    # Calculate sentiment indicators
    sentiment_metrics = df[actual_column].apply(calculate_sentiment_indicators)
    sentiment_df = pd.DataFrame(sentiment_metrics.tolist())
    
    # Calculate basic text statistics
    df['word_count'] = df[actual_column].apply(lambda x: len(str(x).split()) if pd.notna(x) else 0)
    df['char_count'] = df[actual_column].apply(lambda x: len(str(x)) if pd.notna(x) else 0)
    
    # Combine all metrics
    result_df = pd.concat([df, unrest_df, sentiment_df], axis=1)
    
    return result_df


def generate_summary_statistics(df: pd.DataFrame) -> dict:
    """
    Generate summary statistics for the analyzed articles.
    """
    stats = {
        'total_articles': len(df),
        'avg_unrest_score': df['unrest_score'].mean(),
        'max_unrest_score': df['unrest_score'].max(),
        'articles_with_high_unrest': len(df[df['unrest_score'] > 10]),
        'avg_word_count': df['word_count'].mean(),
        'total_protest_mentions': df['protest_mentions'].sum(),
        'total_violence_mentions': df['violence_mentions'].sum(),
        'avg_sentiment_score': df['sentiment_score'].mean(),
    }
    
    return stats


def main():
    """Main execution function."""
    # Path to parquet file
    parquet_path = "DS_Academy___Country_News_2025.parquet"
    
    # Check if file exists
    if not Path(parquet_path).exists():
        print(f"Error: File {parquet_path} not found!")
        return
    
    print("="*60)
    print("NEWS ARTICLE ANALYSIS - POLITICAL UNREST METRICS")
    print("="*60)
    print()
    
    # Load data
    print("Loading data...")
    df = load_news_data(parquet_path)
    print()
    
    # Display sample of data
    print("Sample of loaded data:")
    print(df.head())
    print()
    
    # Calculate metrics
    print("Calculating metrics...")
    df_analyzed = calculate_article_metrics(df)
    print("Metrics calculated successfully!")
    print()
    
    # Generate summary statistics
    print("="*60)
    print("SUMMARY STATISTICS")
    print("="*60)
    stats = generate_summary_statistics(df_analyzed)
    for key, value in stats.items():
        print(f"{key.replace('_', ' ').title()}: {value:.2f}" if isinstance(value, float) else f"{key.replace('_', ' ').title()}: {value}")
    print()
    
    # Show top articles by unrest score
    print("="*60)
    print("TOP 5 ARTICLES BY UNREST SCORE")
    print("="*60)
    top_articles = df_analyzed.nlargest(5, 'unrest_score')[
        ['unrest_score', 'protest_mentions', 'violence_mentions', 
         'political_mentions', 'word_count']
    ]
    print(top_articles)
    print()
    
    # Save results
    output_path = "news_analysis_results.csv"
    df_analyzed.to_csv(output_path, index=False)
    print(f"Results saved to: {output_path}")
    
    # Also save as parquet for efficient storage
    output_parquet = "news_analysis_results.parquet"
    df_analyzed.to_parquet(output_parquet, index=False)
    print(f"Results also saved to: {output_parquet}")
    print()
    
    print("Analysis complete!")


if __name__ == "__main__":
    main()
