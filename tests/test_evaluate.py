"""
tests/test_evaluate.py - Unit tests for LLM Output Evaluation Module.
All tests run locally and offline without making any network or API calls.
"""

import pandas as pd
import pytest
from evaluate import (
    normalize_tokens,
    extract_numbers_from_text,
    calculate_keyword_overlap,
    check_numerical_accuracy,
    evaluate_single_response,
    run_evaluation_suite,
    load_test_cases
)


class TestTokenAndNumberExtraction:
    def test_normalize_tokens(self):
        text = "Hello, FinBuddy! Let's save 50% on rent."
        tokens = normalize_tokens(text)
        assert "hello" in tokens
        assert "finbuddy" in tokens
        assert "save" in tokens
        assert "50" in tokens
        assert "rent" in tokens

    def test_extract_numbers_from_text(self):
        sample = "My income is ₹4,000.50, expenses are ₹2,500, balance is ₹1,500.50 with a -50 penalty."
        nums = extract_numbers_from_text(sample)
        assert 4000.50 in nums
        assert 2500.0 in nums
        assert 1500.50 in nums
        assert -50.0 in nums

    def test_normalize_tokens_keeps_grouped_numbers(self):
        tokens = normalize_tokens("You invested ₹1,20,000 and $5,000.")
        assert "120000" in tokens
        assert "5000" in tokens

    def test_extract_numbers_indian_formats(self):
        nums = extract_numbers_from_text("Save ₹1,00,000 a year, Rs.500 a week, or INR 2,50,000 total.")
        assert 100000.0 in nums
        assert 500.0 in nums
        assert 250000.0 in nums
        assert 0.5 not in nums

    def test_extract_numbers_empty(self):
        assert extract_numbers_from_text("No numbers here!") == []


class TestKeywordOverlap:
    def test_full_keyword_match(self):
        candidate = "The 50/30/20 rule divides income into needs, wants, and savings."
        expected_kw = "50,needs,wants,savings"
        score, matched, missing, jaccard = calculate_keyword_overlap(candidate, expected_kw)
        assert score == 100.0
        assert len(missing) == 0
        assert len(matched) == 4

    def test_partial_keyword_match(self):
        candidate = "Focus on your needs and basic savings first."
        expected_kw = "needs,wants,savings,investments"
        score, matched, missing, _ = calculate_keyword_overlap(candidate, expected_kw)
        assert score == 50.0
        assert "needs" in matched
        assert "savings" in matched
        assert "wants" in missing
        assert "investments" in missing

    def test_zero_keyword_match(self):
        candidate = "The weather outside is very sunny today."
        expected_kw = "budget,finance,savings"
        score, matched, missing, _ = calculate_keyword_overlap(candidate, expected_kw)
        assert score == 0.0
        assert len(missing) == 3


class TestNumericalAccuracy:
    def test_exact_numerical_match(self):
        candidate = "Your total monthly savings will be ₹750."
        is_match, closest, nums = check_numerical_accuracy(candidate, expected_number=750, tolerance=0.01)
        assert is_match is True
        assert closest == 750.0

    def test_tolerance_numerical_match(self):
        candidate = "You should save between 3 and 5.8 months of expenses."
        is_match, closest, _ = check_numerical_accuracy(candidate, expected_number=6.0, tolerance=0.5)
        assert is_match is True
        assert closest == 5.8

    def test_numerical_mismatch(self):
        candidate = "Your remaining balance is ₹200."
        is_match, closest, _ = check_numerical_accuracy(candidate, expected_number=750, tolerance=0.01)
        assert is_match is False
        assert closest == 200.0

    def test_none_expected_number(self):
        candidate = "This is a purely conceptual explanation of budgeting."
        is_match, closest, _ = check_numerical_accuracy(candidate, expected_number=None)
        assert is_match is None
        assert closest is None


class TestSingleEvaluationAndSuite:
    def test_evaluate_single_response_pass(self):
        res = evaluate_single_response(
            test_id="TC_TEST",
            category="Calculation",
            question="What is 1000 minus 300?",
            candidate_response="The balance is 700 with high savings.",
            reference_answer="The balance is 700.",
            expected_keywords_str="balance,savings",
            expected_number=700,
            tolerance=0.01,
            keyword_threshold=50.0
        )
        assert res["overall_status"] == "PASS"
        assert res["numerical_status"] == "PASS"
        assert res["keyword_score"] == 100.0

    def test_evaluate_single_response_fail_due_to_number(self):
        res = evaluate_single_response(
            test_id="TC_FAIL",
            category="Calculation",
            question="What is 1000 minus 300?",
            candidate_response="The balance is 999 with high savings.",
            reference_answer="The balance is 700.",
            expected_keywords_str="balance,savings",
            expected_number=700,
            tolerance=0.01,
            keyword_threshold=50.0
        )
        assert res["overall_status"] == "FAIL"
        assert res["numerical_status"] == "FAIL"

    def test_run_offline_evaluation_suite(self):
        df_cases = load_test_cases("test_cases.csv")
        results_df, summary = run_evaluation_suite(df_cases, client=None)
        
        assert len(results_df) == len(df_cases)
        assert summary["total_tests"] == len(df_cases)
        assert summary["passed_tests"] > 0
        assert summary["evaluation_mode"] == "Offline Sample Dataset"
        assert "keyword_proxy_disclaimer" in summary
