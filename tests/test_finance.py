"""
tests/test_finance.py - Unit tests for FinBuddy financial calculation engine.
All tests run locally without network or API calls.
"""

import pytest
from finance import (
    validate_non_negative_amount,
    calculate_total_expenses,
    calculate_remaining_balance,
    calculate_savings_rate,
    analyze_budget,
    format_currency,
    format_percentage,
    FinanceValidationError
)


class TestValidateAmount:
    def test_valid_integer_and_float(self):
        assert validate_non_negative_amount(100) == 100.0
        assert validate_non_negative_amount(100.556) == 100.56
        assert validate_non_negative_amount("250.75") == 250.75
        assert validate_non_negative_amount(0) == 0.0

    def test_negative_amount_raises_error(self):
        with pytest.raises(FinanceValidationError, match="cannot be negative"):
            validate_non_negative_amount(-50.0)

    def test_invalid_string_raises_error(self):
        with pytest.raises(FinanceValidationError, match="must be a valid number"):
            validate_non_negative_amount("abc")

    def test_none_value_raises_error(self):
        with pytest.raises(FinanceValidationError, match="cannot be empty"):
            validate_non_negative_amount(None)


class TestCalculateTotalExpenses:
    def test_sum_dict_expenses(self):
        expenses = {"Rent": 1200.0, "Groceries": 450.50, "Utilities": 150.25}
        total = calculate_total_expenses(expenses)
        assert total == 1800.75

    def test_sum_list_expenses(self):
        expenses = [500, 250.50, 100]
        total = calculate_total_expenses(expenses)
        assert total == 850.50

    def test_empty_expenses(self):
        assert calculate_total_expenses({}) == 0.0
        assert calculate_total_expenses([]) == 0.0

    def test_negative_expense_in_dict_raises(self):
        with pytest.raises(FinanceValidationError):
            calculate_total_expenses({"Rent": -1000})


class TestCalculateRemainingBalance:
    def test_positive_surplus(self):
        balance = calculate_remaining_balance(4000, 2800)
        assert balance == 1200.0

    def test_exact_break_even(self):
        balance = calculate_remaining_balance(3000, 3000)
        assert balance == 0.0

    def test_negative_deficit(self):
        balance = calculate_remaining_balance(2500, 3200)
        assert balance == -700.0

    def test_invalid_inputs_raise(self):
        with pytest.raises(FinanceValidationError):
            calculate_remaining_balance(-1000, 500)


class TestCalculateSavingsRate:
    def test_standard_savings_rate(self):
        # Remaining balance: 1000, Income: 4000 -> 25.0%
        rate = calculate_savings_rate(4000, 1000)
        assert rate == 25.0

    def test_zero_income_returns_zero(self):
        # Cannot divide by zero income
        rate = calculate_savings_rate(0, 0)
        assert rate == 0.0

    def test_deficit_returns_zero_savings_rate(self):
        # Negative balance means no savings
        rate = calculate_savings_rate(3000, -500)
        assert rate == 0.0

    def test_break_even_returns_zero(self):
        rate = calculate_savings_rate(3000, 0)
        assert rate == 0.0


class TestAnalyzeBudget:
    def test_healthy_budget_analysis(self):
        expenses = {"Rent": 1000, "Food": 400, "Utilities": 200}
        analysis = analyze_budget(income=3000, expenses=expenses)
        
        assert analysis["income"] == 3000.0
        assert analysis["total_expenses"] == 1600.0
        assert analysis["remaining_balance"] == 1400.0
        assert analysis["savings_rate_pct"] == round((1400 / 3000) * 100, 2)
        assert analysis["status"] == "Surplus"
        assert "ideal_50_30_20" in analysis
        assert analysis["ideal_50_30_20"]["needs_target_50"] == 1500.0

    def test_deficit_budget_analysis(self):
        expenses = {"Rent": 2000, "Dining": 1200}
        analysis = analyze_budget(income=3000, expenses=expenses)
        
        assert analysis["total_expenses"] == 3200.0
        assert analysis["remaining_balance"] == -200.0
        assert analysis["savings_rate_pct"] == 0.0
        assert analysis["status"] == "Deficit"


class TestFormattingHelpers:
    def test_format_currency(self):
        assert format_currency(1250.5) == "₹1,250.50"
        assert format_currency(-500) == "-₹500.00"
        assert format_currency(0) == "₹0.00"
        assert format_currency(125000) == "₹1,25,000.00"
        assert format_currency(12345678.9) == "₹1,23,45,678.90"
        assert format_currency(999) == "₹999.00"
        assert format_currency(75000, decimals=0) == "₹75,000"

    def test_format_percentage(self):
        assert format_percentage(25.555) == "25.56%"
        assert format_percentage(0) == "0.00%"
