"""
evaluate.py - LLM Output Evaluation Module for FinBuddy
Evaluates financial chatbot outputs against reference answers and ground truth metrics.

IMPORTANT METHODOLOGY NOTICE:
- Keyword overlap is a simple, transparent heuristic proxy measuring terminology recall.
  It is NOT definitive proof of factual correctness or reasoning validity.
- Numerical checks verify exact or tolerance-based mathematical precision.
"""

import os
import re
import string
from typing import Dict, List, Optional, Tuple, Union
import pandas as pd
from dotenv import load_dotenv

import guardrails

# Optional import of OpenAI to avoid hard crashes if not configured
try:
    from openai import OpenAI
except ImportError:
    OpenAI = None


def normalize_tokens(text: str) -> set:
    """
    Normalizes text into a set of alphanumeric lowercase tokens.
    Removes common punctuation and splits on whitespace.
    """
    if not text or not isinstance(text, str):
        return set()
    
    # Join digit-grouping commas (1,000 / 1,00,000) so numbers stay single tokens
    text = re.sub(r'(?<=\d),(?=\d)', '', text)
    # Strip punctuation and convert to lowercase
    cleaned = re.sub(r'[^\w\s]', ' ', text.lower())
    tokens = {word for word in cleaned.split() if word}
    return tokens


def extract_numbers_from_text(text: str) -> List[float]:
    """
    Extracts all numeric values (integers and floats) from a string,
    handling currency symbols (₹, Rs., INR), commas (1,000 and 1,00,000), percentages (25%), and negative signs.
    """
    if not text or not isinstance(text, str):
        return []
    
    # Remove commas used in numbers like 1,000 or Indian-style 1,00,000
    cleaned = text.replace(",", "")
    # Drop rupee prefixes so "Rs.500" is not misread as ".500"
    cleaned = re.sub(r'(?i)\b(?:rs|inr)\.?\s*', ' ', cleaned)
    
    # Matches patterns like -500, 1000, 25.5, 0.01
    pattern = r'[-+]?\d*\.?\d+'
    matches = re.findall(pattern, cleaned)
    
    numbers = []
    for m in matches:
        if m in ('', '.', '-', '+'):
            continue
        try:
            val = float(m)
            numbers.append(round(val, 2))
        except ValueError:
            pass
            
    return numbers


def calculate_keyword_overlap(
    candidate_text: str,
    expected_keywords_str: str,
    reference_answer: str = ""
) -> Tuple[float, List[str], List[str], float]:
    """
    Computes keyword recall against expected keywords and reference answer token overlap.
    
    NOTE: Keyword overlap is a heuristic proxy measuring lexical alignment,
    NOT proof of factual correctness.
    
    Args:
        candidate_text: Model output response.
        expected_keywords_str: Comma-separated list of expected keywords.
        reference_answer: Gold-standard reference answer.
        
    Returns:
        tuple: (
            keyword_recall_score (0.0 to 100.0),
            matched_keywords list,
            missing_keywords list,
            reference_jaccard_similarity (0.0 to 100.0)
        )
    """
    candidate_tokens = normalize_tokens(candidate_text)
    
    # 1. Parse expected keywords
    if expected_keywords_str and isinstance(expected_keywords_str, str) and expected_keywords_str.strip():
        keywords = [k.strip().lower() for k in expected_keywords_str.split(",") if k.strip()]
    else:
        keywords = []
        
    matched = []
    missing = []
    
    if keywords:
        for kw in keywords:
            kw_tokens = normalize_tokens(kw)
            # If multi-word keyword, check if all tokens are in candidate or substring in candidate
            if kw in candidate_text.lower() or kw_tokens.issubset(candidate_tokens):
                matched.append(kw)
            else:
                missing.append(kw)
        keyword_recall = (len(matched) / len(keywords)) * 100.0
    else:
        # Default to 100% if no specific keywords required
        keyword_recall = 100.0

    # 2. Reference Jaccard similarity
    ref_tokens = normalize_tokens(reference_answer)
    if ref_tokens and candidate_tokens:
        intersection = candidate_tokens.intersection(ref_tokens)
        union = candidate_tokens.union(ref_tokens)
        jaccard = (len(intersection) / len(union)) * 100.0 if union else 0.0
    else:
        jaccard = 0.0

    return round(keyword_recall, 2), matched, missing, round(jaccard, 2)


def check_numerical_accuracy(
    candidate_text: str,
    expected_number: Optional[Union[float, int, str]],
    tolerance: Optional[Union[float, int, str]] = 0.01
) -> Tuple[Optional[bool], Optional[float], List[float]]:
    """
    Verifies if any number extracted from candidate text matches the expected number
    within the specified absolute tolerance.
    
    Args:
        candidate_text: Generated response text.
        expected_number: Target number expected in the answer (e.g. 750 or 25).
        tolerance: Allowed deviation between target and generated numbers.
        
    Returns:
        tuple: (
            is_match: True if matched, False if not matched, None if no number expected,
            closest_value: The closest number found in candidate text,
            all_found: List of all numbers extracted from text
        )
    """
    if expected_number is None or (isinstance(expected_number, float) and pd.isna(expected_number)):
        return None, None, []
        
    try:
        target = float(expected_number)
    except (ValueError, TypeError):
        return None, None, []
        
    try:
        tol = float(tolerance) if tolerance is not None and not (isinstance(tolerance, float) and pd.isna(tolerance)) else 0.01
    except (ValueError, TypeError):
        tol = 0.01

    found_numbers = extract_numbers_from_text(candidate_text)
    if not found_numbers:
        return False, None, []

    closest = min(found_numbers, key=lambda n: abs(n - target))
    is_match = abs(closest - target) <= tol
    return is_match, closest, found_numbers


def evaluate_single_response(
    test_id: str,
    category: str,
    question: str,
    candidate_response: str,
    reference_answer: str,
    expected_keywords_str: str,
    expected_number: Optional[Union[float, int, str]],
    tolerance: Optional[Union[float, int, str]] = 0.01,
    keyword_threshold: float = 50.0
) -> Dict[str, Union[str, float, bool, list]]:
    """
    Evaluates a single test case response against reference criteria.
    """
    kw_score, matched_kw, missing_kw, jaccard_score = calculate_keyword_overlap(
        candidate_response, expected_keywords_str, reference_answer
    )
    
    num_match, closest_num, all_nums = check_numerical_accuracy(
        candidate_response, expected_number, tolerance
    )
    
    # Test passes if:
    # 1. Keyword recall meets or exceeds threshold
    # 2. Numerical check passes (if numerical check was required)
    passed_keyword = kw_score >= keyword_threshold
    passed_numerical = (num_match is True) if num_match is not None else True
    overall_pass = passed_keyword and passed_numerical

    return {
        "id": test_id,
        "category": category,
        "question": question,
        "candidate_response": candidate_response,
        "reference_answer": reference_answer,
        "keyword_score": kw_score,
        "jaccard_score": jaccard_score,
        "matched_keywords": matched_kw,
        "missing_keywords": missing_kw,
        "expected_number": expected_number if pd.notna(expected_number) else None,
        "found_closest_number": closest_num,
        "numerical_status": "PASS" if num_match is True else ("FAIL" if num_match is False else "N/A"),
        "overall_status": "PASS" if overall_pass else "FAIL"
    }


def generate_live_response(client, model_name: str, question: str) -> str:
    """Answer exactly as the app does: topic check first, then the finance-only system prompt."""
    if not guardrails.is_allowed(guardrails.classify(question, [], client=client, model=model_name)):
        return guardrails.OFF_TOPIC_REPLY
    use_low = guardrails.is_reasoning_model(model_name)
    try:
        resp_kwargs = {"reasoning": {"effort": "low"}} if use_low else {}
        api_response = client.responses.create(
            model=model_name, input=question, instructions=guardrails.SYSTEM_PROMPT, **resp_kwargs
        )
        if api_response.output_text:
            return api_response.output_text
    except Exception:
        pass  # Providers without the Responses API (Groq, GitHub Models, Gemini) use Chat Completions.
    try:
        chat_kwargs = {"reasoning_effort": "low"} if use_low else {}
        chat_resp = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": guardrails.SYSTEM_PROMPT},
                {"role": "user", "content": question},
            ],
            **chat_kwargs,
        )
        return chat_resp.choices[0].message.content or ""
    except Exception as e:
        return f"API Call Failed: {type(e).__name__} ({str(e)[:60]})"


def run_evaluation_suite(
    test_cases_df: pd.DataFrame,
    candidate_responses: Optional[List[str]] = None,
    client: Optional[object] = None,
    model_name: Optional[str] = None,
    keyword_threshold: float = 50.0
) -> Tuple[pd.DataFrame, Dict[str, Union[int, float, str]]]:
    """
    Runs the evaluation suite on the provided dataframe.
    
    If candidate_responses is None:
      - Uses offline_sample_response column if client is None
      - Or queries the OpenAI API if client and model_name are explicitly provided
      
    Returns:
        tuple: (results_df, summary_metrics_dict)
    """
    results = []
    mode = "Offline Sample Dataset"

    for idx, row in test_cases_df.iterrows():
        test_id = str(row.get("id", f"TC{idx+1}"))
        category = str(row.get("category", "General"))
        question = str(row.get("question", ""))
        ref_answer = str(row.get("reference_answer", ""))
        expected_kw = str(row.get("expected_keywords", ""))
        expected_num = row.get("expected_number", None)
        tol = row.get("numerical_tolerance", 0.01)
        
        # Determine candidate response
        if candidate_responses is not None and idx < len(candidate_responses):
            response_text = candidate_responses[idx]
        elif client is not None and model_name:
            mode = f"Live API (Model: {model_name})"
            response_text = generate_live_response(client, model_name, question)

        else:
            response_text = str(row.get("offline_sample_response", ""))

        result = evaluate_single_response(
            test_id=test_id,
            category=category,
            question=question,
            candidate_response=response_text,
            reference_answer=ref_answer,
            expected_keywords_str=expected_kw,
            expected_number=expected_num,
            tolerance=tol,
            keyword_threshold=keyword_threshold
        )
        results.append(result)

    results_df = pd.DataFrame(results)
    
    total = len(results_df)
    passed = int((results_df["overall_status"] == "PASS").sum()) if total > 0 else 0
    failed = total - passed
    pass_rate = round((passed / total * 100.0), 2) if total > 0 else 0.0
    avg_kw = round(float(results_df["keyword_score"].mean()), 2) if total > 0 else 0.0
    
    # Numerical checks summary
    num_applicable = results_df[results_df["numerical_status"].isin(["PASS", "FAIL"])]
    if len(num_applicable) > 0:
        num_passed = int((num_applicable["numerical_status"] == "PASS").sum())
        num_acc = round((num_passed / len(num_applicable) * 100.0), 2)
    else:
        num_acc = 100.0

    summary = {
        "evaluation_mode": mode,
        "total_tests": total,
        "passed_tests": passed,
        "failed_tests": failed,
        "pass_rate_pct": pass_rate,
        "average_keyword_overlap_score": avg_kw,
        "numerical_accuracy_pct": num_acc,
        "keyword_proxy_disclaimer": "Keyword overlap is a heuristic lexical proxy; not proof of factual correctness."
    }

    return results_df, summary


def load_test_cases(csv_path: str = "test_cases.csv") -> pd.DataFrame:
    """Loads and validates test cases from CSV file."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Test cases file not found at: {csv_path}")
    return pd.read_csv(csv_path)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="FinBuddy LLM Output Evaluation Runner")
    parser.add_argument("--csv", default="test_cases.csv", help="Path to test cases CSV")
    parser.add_argument("--live", action="store_true", help="Run against live OpenAI API model (requires OPENAI_API_KEY)")
    parser.add_argument("--model", default=None, help="OpenAI Model override (default: OPENAI_MODEL from .env)")
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("FinBuddy - LLM Output Evaluation Suite")
    print("=" * 70)
    
    df_cases = load_test_cases(args.csv)
    print(f"Loaded {len(df_cases)} test cases from {args.csv}")
    
    client_obj = None
    selected_model = None
    
    if args.live:
        load_dotenv()
        api_key = os.getenv("OPENAI_API_KEY")
        selected_model = args.model or os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
        if not api_key:
            print("[ERROR] OPENAI_API_KEY is not set. Cannot run live evaluation.")
            exit(1)
        base_url = os.getenv("OPENAI_BASE_URL", "").strip() or None
        client_obj = OpenAI(api_key=api_key, base_url=base_url)
        print(f"Running in LIVE API mode using model: {selected_model} (Base URL: {base_url or 'default'})")
    else:
        print("Running in OFFLINE mode using pre-recorded sample responses (zero API spend).")
        
    results_table, summary_stats = run_evaluation_suite(
        test_cases_df=df_cases,
        client=client_obj,
        model_name=selected_model
    )
    
    print("\n--- Summary Metrics ---")
    for k, v in summary_stats.items():
        print(f"  {k}: {v}")
        
    print("\n--- Test Results Breakdown ---")
    cols = ["id", "category", "keyword_score", "numerical_status", "overall_status"]
    print(results_table[cols].to_string(index=False))
