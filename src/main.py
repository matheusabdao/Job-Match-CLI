import sys
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from colorama import Fore, Style, init

# Initialize colors
init(autoreset=True)

def calculate_match(resume_text, job_description):
    """
    Uses TF-IDF and Cosine Similarity to calculate how well the resume matches the job.
    """
    # Create a list with both texts
    documents = [resume_text, job_description]
    
    # Create the TF-IDF Vectorizer
    # This converts text into numbers based on word importance
    tfidf = TfidfVectorizer(stop_words='english')
    
    try:
        tfidf_matrix = tfidf.fit_transform(documents)
    except ValueError:
        return 0.0, []

    # Calculate similarity (0 to 1)
    match_percentage = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0] * 100
    
    # Find missing keywords (simple approach)
    feature_names = tfidf.get_feature_names_out()
    resume_vector = tfidf_matrix[0].toarray()[0]
    job_vector = tfidf_matrix[1].toarray()[0]
    
    missing_keywords = []
    for i, word in enumerate(feature_names):
        if job_vector[i] > 0 and resume_vector[i] == 0:
            missing_keywords.append(word)
            
    # Sort missing keywords by importance (TF-IDF score in job description)
    # This is a bit advanced but cool: suggests words that have high weight in Job but 0 in Resume
    missing_keywords.sort(key=lambda x: job_vector[list(feature_names).index(x)], reverse=True)
    
    return match_percentage, missing_keywords[:5] # Return top 5 missing

def main():
    print(f"{Fore.CYAN}=== AI Job Matcher CLI ==={Style.RESET_ALL}")
    print("Paste your Resume text (one line or paragraph):")
    resume = input(f"{Fore.YELLOW}> {Style.RESET_ALL}")
    
    print("\nPaste the Job Description:")
    job = input(f"{Fore.YELLOW}> {Style.RESET_ALL}")
    
    if not resume or not job:
        print(f"{Fore.RED}Error: Both texts are required!{Style.RESET_ALL}")
        return

    print(f"\n{Fore.BLUE}Analyzing...{Style.RESET_ALL}")
    score, missing = calculate_match(resume, job)
    
    print(f"\n{Fore.GREEN}Match Score: {score:.2f}%{Style.RESET_ALL}")
    
    if score < 50:
        print(f"{Fore.RED}Low match. Consider adding more keywords.{Style.RESET_ALL}")
    elif score < 80:
        print(f"{Fore.YELLOW}Good match! But can be improved.{Style.RESET_ALL}")
    else:
        print(f"{Fore.GREEN}Excellent match! You are ready to apply.{Style.RESET_ALL}")
        
    if missing:
        print(f"\n{Fore.MAGENTA}Top Missing Keywords (Try adding these):{Style.RESET_ALL}")
        for word in missing:
            print(f"- {word}")

if __name__ == "__main__":
    main()
