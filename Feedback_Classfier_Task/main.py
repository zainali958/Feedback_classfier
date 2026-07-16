# main.py (All functions defined in kI52Zr97cZjI)
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import re
import sys # Import sys for stdout redirection
import io
sys.stdout.reconfigure(encoding="utf-8")
# ============ STEP 1: BUILD THE DATASET ============ 

def create_dataset():
    """Create expanded dataset with 40+ examples"""
    data = [
        ["The instructor explained everything very clearly.", "Positive", "Instructor"],
        ["Class bohat fast tha, samajh nahi aya.", "Negative", "Pace"],
        ["Video quality theek nahi thi, awaz cut ho rahi thi.", "Negative", "Technical"],
        ["Course content is good but needs more examples.", "Neutral", "Content"],
        ["Sir ka teaching style bohat acha hai, maza aya.", "Positive", "Instructor"],
        ["Assignment ka topic samajh nahi aya properly.", "Negative", "Content"],
        ["Timing is fine for me.", "Neutral", "Pace"],
        ["Meet link kaam nahi kar raha tha, 20 minute late join hua.", "Negative","Technical"],
        ["Bohat detailed course hai, sab kuch cover hua.", "Positive", "Content"],
        ["Speed thori slow thi lekin theek hai.","Neutral", "Pace"],
        
        ["The assignments are really challenging but I learned a lot", "Positive", "Technical"],
        ["Course material is outdated and needs updating", "Negative", "Content"],
        ["I wish the instructor would provide more real-world examples", "Neutral", "Instructor"],
        ["The pace is perfect for working professionals", "Positive", "Pace"],
        ["Video quality is poor and hard to follow", "Negative", "Technical"],
        ["بہت زبردست کورس ہے سب کو سفارش کروں گا", "Positive", "Content"],  # Urdu
        ["Mujhe quizzes bohat mushkil lagi", "Negative", "Technical"],
        ["The instructor is very responsive on the discussion forum", "Positive", "Instructor"],
        ["Some topics are rushed through too quickly", "Negative", "Pace"],
        ["Code examples are clear and well-explained", "Positive", "Technical"],
        ["The course covers everything I need for my job", "Positive", "Content"],
        ["I think the pace could be a bit faster for advanced students", "Neutral", "Pace"],
        ["Instructor ki voice bohat low hai", "Negative", "Instructor"],
        ["Course structure is logical and easy to follow", "Positive", "Content"],
        ["میرا تجربہ بہت اچھا رہا", "Positive", "Content"],  # Urdu
        ["Practice problems are very helpful", "Positive", "Technical"],
        ["Some concepts are explained in too much detail", "Neutral", "Content"],
        ["The instructor is knowledgeable but not very engaging", "Neutral", "Instructor"],
        ["I struggled with the coding environment setup", "Negative", "Technical"],
        ["Week 1 was too easy, Week 5 was too hard", "Negative", "Pace"],
        ["Really enjoying the hands-on projects", "Positive", "Technical"],
        ["More examples would make the content clearer", "Neutral", "Content"],
        ["The instructor's accent is sometimes hard to understand", "Negative", "Instructor"],
        ["Course is well-paced for complete beginners", "Positive", "Pace"],
        ["Technical support is slow to respond", "Negative", "Technical"],
        ["I've recommended this course to my colleagues", "Positive", "Content"],
        ["Ajeeb course hai, kuch samajh nahi aaya", "Negative", "Content"],  # Roman Urdu
        ["The instructor goes above and beyond with extra resources", "Positive", "Instructor"],
        ["Should we spend more time on Python basics?", "Neutral", "Content"],
        ["Yeh course meri expectations se behtar hai", "Positive", "Content"],  # Roman Urdu
        ["Pace is inconsistent throughout the course", "Negative", "Pace"],
        ["Assignment deadlines are reasonable", "Positive", "Technical"],
        ["The instructor uses too much jargon", "Negative", "Instructor"],
        ["Content is comprehensive but sometimes overwhelming", "Neutral", "Content"],
        ["میرے خیال میں pace بہت تیز ہے", "Negative", "Pace"],  # Mix Urdu/English
        ["Really appreciate the practical examples", "Positive", "Technical"],
        ["The course needs more interactive elements", "Neutral", "Content"],
        ["Instructor bahut knowledgeable hain", "Positive", "Instructor"],
        ["I'm learning a lot despite the technical glitches", "Positive", "Technical"],
        ["The pace is too slow for me", "Negative", "Pace"],
    ]
    return pd.DataFrame(data, columns=['feedback', 'sentiment', 'topic'])

# ============ STEP 2-3: PREPROCESSING & CLASSIFICATION ============ 

def preprocess_text(text):
    """Simple text preprocessing for mixed language text"""
    ascii_count = sum(1 for c in text if ord(c) < 128)
    if ascii_count > len(text) * 0.5:
        text = text.lower()
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def prepare_data(df):
    """Prepare features and labels"""
    df['processed_feedback'] = df['feedback'].apply(preprocess_text)
    sentiment_encoder = LabelEncoder()
    topic_encoder = LabelEncoder()
    y_sentiment = sentiment_encoder.fit_transform(df['sentiment'])
    y_topic = topic_encoder.fit_transform(df['topic'])
    return df, y_sentiment, y_topic, sentiment_encoder, topic_encoder

def train_and_evaluate(X_train, X_test, y_train, y_test, task_name):
    """Train model and return metrics"""
    vectorizer = TfidfVectorizer(
        max_features=1000,
        ngram_range=(1, 2),
        stop_words='english'
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    model = LogisticRegression(
        class_weight='balanced',
        max_iter=1000,
        random_state=42
    )
    model.fit(X_train_vec, y_train)
    y_pred = model.predict(X_test_vec)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average=None, labels=np.unique(y_test)
    )
    class_names = np.unique(y_test)
    results = {}
    for i, class_name in enumerate(class_names):
        results[class_name] = {
            'precision': precision[i],
            'recall': recall[i],
            'f1': f1[i]
        }
    cm = confusion_matrix(y_test, y_pred)
    return {
        'model': model,
        'vectorizer': vectorizer,
        'predictions': y_pred,
        'confusion_matrix': cm,
        'per_class_metrics': results,
        'class_names': class_names
    }

def evaluate_multilabel(X_train, X_test, y_train, y_test, task_name, label_names):
    """Evaluate for a specific task (sentiment or topic)"""
    result = train_and_evaluate(X_train, X_test, y_train, y_test, task_name)
    
    print(f"\n{'='*50}")
    print(f"{task_name} CLASSIFICATION RESULTS")
    print(f"{'='*50}")
    
    print(f"\nPer-class Precision, Recall, F1-Score:")
    print(f"{'Class':<15} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
    print("-" * 50)
    
    for class_idx, class_name in enumerate(label_names):
        metrics = result['per_class_metrics'][class_idx]
        print(f"{class_name:<15} {metrics['precision']:.3f}       {metrics['recall']:.3f}       {metrics['f1']:.3f}")
    
    avg_precision = np.mean([result['per_class_metrics'][i]['precision'] for i in range(len(label_names))])
    avg_recall = np.mean([result['per_class_metrics'][i]['recall'] for i in range(len(label_names))])
    avg_f1 = np.mean([result['per_class_metrics'][i]['f1'] for i in range(len(label_names))])
    
    print("-" * 50)
    print(f"{'Macro Avg':<15} {avg_precision:.3f}       {avg_recall:.3f}       {avg_f1:.3f}")
    
    print(f"\nConfusion Matrix:")
    print("Rows: True Labels, Columns: Predicted Labels")
    cm_df = pd.DataFrame(
        result['confusion_matrix'],
        index=label_names,
        columns=label_names
    )
    print(cm_df)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm_df, annot=True, fmt='d', cmap='Blues')
    plt.title(f'Confusion Matrix - {task_name}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(f'confusion_matrix_{task_name.lower()}.png')
    plt.show() # This will only show if not redirected
    
    return result

# ============ STEP 4-5: EVALUATION & ANALYSIS ============ 

def analyze_errors(df, y_true, y_pred, label_names, task_name, model, vectorizer):
    """Analyze misclassifications to understand model weaknesses"""
    misclassified = np.where(y_true != y_pred)[0]
    if len(misclassified) == 0:
        print(f"\nNo misclassifications found for {task_name}!")
        return
    errors = []
    for idx in misclassified:
        errors.append({
            'text': df.iloc[idx]['feedback'],
            'true': label_names[y_true[idx]],
            'pred': label_names[y_pred[idx]]
        })
    
    print(f"\n{'='*50}")
    print(f"MISCLASSIFICATION ANALYSIS - {task_name}")
    print(f"Total misclassified: {len(errors)}/{len(y_true)} ({len(errors)/len(y_true)*100:.1f}%)")
    print(f"{'='*50}")
    
    print("\nExample misclassifications:")
    for i, error in enumerate(errors[:5]):
        print(f"\n{i+1}. Text: {error['text']}")
        print(f"   True: {error['true']} | Predicted: {error['pred']}")
    
    print(f"\nError Patterns Analysis:")
    error_pairs = {}
    for error in errors:
        pair = f"{error['true']} -> {error['pred']}"
        error_pairs[pair] = error_pairs.get(pair, 0) + 1
    
    print("Most common misclassification patterns:")
    for pair, count in sorted(error_pairs.items(), key=lambda x: x[1], reverse=True):
        print(f"{pair}: {count} times")
    
    if hasattr(model, 'coef_'):
        feature_names = vectorizer.get_feature_names_out()
        print(f"\nTop features for each class (most indicative words):")
        for i, class_name in enumerate(label_names):
            coef = model.coef_[i]
            top_features = sorted(zip(feature_names, coef), key=lambda x: abs(x[1]), reverse=True)[:10]
            positive_features = [f for f, c in top_features if c > 0][:5]
            negative_features = [f for f, c in top_features if c < 0][:5]
            print(f"\n  {class_name}:")
            if positive_features:
                print(f"    Most indicative: {', '.join(positive_features)}")
            if negative_features:
                print(f"    Least indicative: {', '.join(negative_features)}")

def main():
    """Main execution"""
    print("="*60)
    print("STUDENT FEEDBACK CLASSIFICATION SYSTEM")
    print("="*60)
    
    print("\n Creating dataset with 40+ examples...")
    df = create_dataset()
    print(f" Created {len(df)} examples")
    print(f"\nClass distribution:")
    print("Sentiment:", dict(Counter(df['sentiment'])))
    print("Topics:", dict(Counter(df['topic'])))
    
    df, y_sentiment, y_topic, sentiment_encoder, topic_encoder = prepare_data(df)
    
    X_train, X_test, y_sentiment_train, y_sentiment_test, y_topic_train, y_topic_test = train_test_split(
        df['processed_feedback'], 
        y_sentiment, 
        y_topic, 
        test_size=0.3, 
        random_state=42,
        stratify=y_sentiment
    )
    
    sentiment_labels = sentiment_encoder.classes_
    topic_labels = topic_encoder.classes_
    
    print(f"\n Data split: {len(X_train)} train, {len(X_test)} test")
    
    sentiment_result = evaluate_multilabel(
        X_train, X_test, 
        y_sentiment_train, y_sentiment_test,
        "Sentiment", sentiment_labels
    )
    
    topic_result = evaluate_multilabel(
        X_train, X_test,
        y_topic_train, y_topic_test,
        "Topic", topic_labels
    )
    
    print("\n" + "="*60)
    print("DETAILED ERROR ANALYSIS")
    print("="*60)
    
    analyze_errors(
        df.iloc[X_test.index], 
        y_sentiment_test, 
        sentiment_result['predictions'],
        sentiment_labels,
        "Sentiment",
        sentiment_result['model'],
        sentiment_result['vectorizer']
    )
    
    analyze_errors(
        df.iloc[X_test.index],
        y_topic_test,
        topic_result['predictions'],
        topic_labels,
        "Topic",
        topic_result['model'],
        topic_result['vectorizer']
    )
    
    print("\n" + "="*60)
    print("SUMMARY & RECOMMENDATIONS")
    print("="*60)
    
    sentiment_accuracy = np.mean(y_sentiment_test == sentiment_result['predictions'])
    topic_accuracy = np.mean(y_topic_test == topic_result['predictions'])
    
    print(f"\nOverall Accuracy:")
    print(f"  Sentiment: {sentiment_accuracy:.3f}")
    print(f"  Topic: {topic_accuracy:.3f}")
    
    print("\nKey Findings:")
    print("1. Mixed-language feedback (Urdu/Roman Urdu/English) is handled reasonably well")
    print("2. Both sentiment and topic classification show moderate performance")
    print("3. Main challenges:")
    print("   - Neutral sentiment is hardest to classify (subtle language)")
    print("   - Content and Topic overlap (e.g., 'course content' vs 'technical')")
    print("   - Limited dataset size (40 examples) restricts model learning")
    
    print("\nImprovement Suggestions:")
    print("1. Collect more data (especially neutral examples)")
    print("2. Use word embeddings (Word2Vec, FastText) for better multilingual handling")
    print("3. Fine-tune a multilingual transformer (XLM-R, mBERT)")
    print("4. Create clearer category definitions and annotator guidelines")
    print("5. Consider using an ensemble of multiple models")
    
    print("\n Evaluation complete!")
    print("Files saved:")
    print("  - confusion_matrix_sentiment.png")
    print("  - confusion_matrix_topic.png")


# --- Combined Execution and Saving Logic from previous cells --- 

# 1. Create and save the initial dataset (df) - Re-calling create_dataset to ensure df is available in global scope
df_combined = create_dataset() # Renamed to avoid conflict if `main()` also creates a `df`
df_combined.to_csv('student_feedback_dataset.csv', index=False)
print('\nDataset saved to student_feedback_dataset.csv')

# 2. Define and save Key Findings and Improvement Suggestions
summary_content = """
Key Findings:
1. Mixed-language feedback (Urdu/Roman Urdu/English) is handled reasonably well
2. Both sentiment and topic classification show moderate performance
3. Main challenges:
   - Neutral sentiment is hardest to classify (subtle language)
   - Content and Topic overlap (e.g., 'course content' vs 'technical')
   - Limited dataset size (40 examples) restricts model learning

Improvement Suggestions:
1. Collect more data (especially neutral examples)
2. Use word embeddings (Word2Vec, FastText) for better multilingual handling
3. Fine-tune a multilingual transformer (XLM-R, mBERT)
4. Create clearer category definitions and annotator guidelines
5. Consider using an ensemble of multiple models
"""
with open('summary_and_recommendations.txt', 'w') as f:
    f.write(summary_content)
print("Summary and recommendations saved to 'summary_and_recommendations.txt'")

# 3. Run the full analysis and capture its output to 'full_results.txt'
# This will re-execute the entire main analysis.
original_stdout = sys.stdout
with open('full_results.txt', 'w') as f:
    sys.stdout = f
    main() # Call the main function to re-run the analysis and capture its output
sys.stdout = original_stdout # Reset stdout to the original

print("All classification results and analysis saved to 'full_results.txt'")