"""
finance.py - Financial Calculation Engine for FinBuddy
All financial mathematics are strictly computed deterministically in Python,
never delegated to LLM hallucination.
"""

from typing import Dict, List, Optional, Tuple, Union
import math


class FinanceValidationError(ValueError):
    """Custom exception raised for invalid financial inputs."""
    pass


def validate_non_negative_amount(value: Union[int, float, str], field_name: str = "Amount") -> float:
    """
    Validates that a financial amount is a finite, non-negative number.
    
    Args:
        value: Numeric or string representation of a currency value.
        field_name: Descriptive name of the input field for error messages.
        
    Returns:
        float: Validated amount rounded to 2 decimal places.
        
    Raises:
        FinanceValidationError: If input is non-numeric, negative, NaN, or infinite.
    """
    if value is None:
        raise FinanceValidationError(f"{field_name} cannot be empty.")
    
    try:
        num = float(value)
    except (ValueError, TypeError):
        raise FinanceValidationError(f"{field_name} must be a valid number, received: '{value}'.")
        
    if math.isnan(num) or math.isinf(num):
        raise FinanceValidationError(f"{field_name} must be a finite number.")
        
    if num < 0:
        raise FinanceValidationError(f"{field_name} cannot be negative. Received: {num:.2f}.")
        
    return round(num, 2)


def calculate_total_expenses(expenses: Union[Dict[str, float], List[float]]) -> float:
    """
    Calculates the total monthly expenses from a dictionary or list of expenses.
    
    Args:
        expenses: Either a dict mapping category names to amounts, or a list of amounts.
        
    Returns:
        float: Total expenses rounded to 2 decimal places.
    """
    if not expenses:
        return 0.0
        
    total = 0.0
    if isinstance(expenses, dict):
        for category, amt in expenses.items():
            valid_amt = validate_non_negative_amount(amt, field_name=f"Expense '{category}'")
            total += valid_amt
    elif isinstance(expenses, (list, tuple)):
        for idx, amt in enumerate(expenses, start=1):
            valid_amt = validate_non_negative_amount(amt, field_name=f"Expense #{idx}")
            total += valid_amt
    else:
        raise FinanceValidationError("Expenses must be provided as a dictionary or a list.")
        
    return round(total, 2)


def calculate_remaining_balance(income: Union[int, float, str], total_expenses: Union[int, float, str]) -> float:
    """
    Calculates remaining balance: Income - Total Expenses.
    
    Args:
        income: Total monthly income (must be non-negative).
        total_expenses: Total monthly expenses (must be non-negative).
        
    Returns:
        float: Remaining balance (can be positive, zero, or negative if over budget).
    """
    valid_income = validate_non_negative_amount(income, field_name="Monthly Income")
    valid_expenses = validate_non_negative_amount(total_expenses, field_name="Total Expenses")
    
    balance = valid_income - valid_expenses
    return round(balance, 2)


def calculate_savings_rate(income: Union[int, float, str], remaining_balance: Union[int, float, str]) -> float:
    """
    Calculates the savings rate as a percentage of income.
    
    Formula: (Remaining Balance / Monthly Income) * 100
    
    Rules:
    - If income <= 0, savings rate is 0.0% (cannot compute meaningful rate with non-positive income).
    - If remaining balance <= 0 (deficit or break-even), savings rate is 0.0%.
    - If remaining balance > 0 and income > 0, returns (remaining_balance / income) * 100.
    
    Args:
        income: Monthly income (must be >= 0).
        remaining_balance: Remaining balance after all expenses.
        
    Returns:
        float: Savings rate percentage rounded to 2 decimal places (0.0 to 100.0+).
    """
    valid_income = validate_non_negative_amount(income, field_name="Monthly Income")
    
    try:
        balance_num = float(remaining_balance)
        if math.isnan(balance_num) or math.isinf(balance_num):
            raise ValueError
    except (ValueError, TypeError):
        raise FinanceValidationError(f"Remaining balance must be a finite number, received: '{remaining_balance}'.")

    if valid_income <= 0.0:
        return 0.0

    if balance_num <= 0.0:
        return 0.0

    rate = (balance_num / valid_income) * 100.0
    return round(rate, 2)


def analyze_budget(income: Union[int, float, str], expenses: Dict[str, float]) -> Dict[str, Union[float, str, dict]]:
    """
    Comprehensive budget calculation and health diagnosis.
    
    Args:
        income: Monthly income.
        expenses: Dictionary mapping category names to amounts.
        
    Returns:
        dict: Complete breakdown containing:
            - income
            - total_expenses
            - remaining_balance
            - savings_rate_pct
            - status ("Surplus", "Balanced", "Deficit", or "Zero Income")
            - expense_breakdown (pct of income per category)
            - 50/30/20 benchmark guideline
    """
    valid_income = validate_non_negative_amount(income, field_name="Monthly Income")
    total_exp = calculate_total_expenses(expenses)
    balance = calculate_remaining_balance(valid_income, total_exp)
    savings_rate = calculate_savings_rate(valid_income, balance)
    
    # Financial health status
    if valid_income == 0.0:
        status = "Zero Income"
    elif balance > 0:
        status = "Surplus"
    elif balance == 0:
        status = "Balanced"
    else:
        status = "Deficit"
        
    # Breakdown percentages relative to income
    expense_breakdown = {}
    for cat, amt in expenses.items():
        val = validate_non_negative_amount(amt, field_name=f"Expense '{cat}'")
        pct = (val / valid_income * 100.0) if valid_income > 0 else 0.0
        expense_breakdown[cat] = {
            "amount": val,
            "percentage_of_income": round(pct, 2)
        }
        
    # 50/30/20 Ideal Targets for educational context
    ideal_50_30_20 = {
        "needs_target_50": round(valid_income * 0.50, 2),
        "wants_target_30": round(valid_income * 0.30, 2),
        "savings_target_20": round(valid_income * 0.20, 2)
    }

    return {
        "income": valid_income,
        "total_expenses": total_exp,
        "remaining_balance": balance,
        "savings_rate_pct": savings_rate,
        "status": status,
        "expense_breakdown": expense_breakdown,
        "ideal_50_30_20": ideal_50_30_20
    }


def format_inr(amount: float, decimals: int = 2) -> str:
    """Formats a number using the Indian digit grouping system (e.g. 12,34,567.00)."""
    whole, _, frac = f"{abs(amount):.{decimals}f}".partition(".")
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        if head:
            groups.insert(0, head)
        whole = ",".join(groups + [tail])
    return whole + (f".{frac}" if frac else "")


def format_currency(amount: float, decimals: int = 2) -> str:
    """Formats a float as Indian Rupees with lakh/crore grouping, e.g. ₹1,25,000.00."""
    sign = "-" if amount < 0 else ""
    return f"{sign}₹{format_inr(amount, decimals)}"


def format_percentage(pct: float) -> str:
    """Formats a float as standard percentage representation."""
    from decimal import Decimal, ROUND_HALF_UP
    try:
        d = Decimal(str(pct)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        return f"{d}%"
    except Exception:
        return f"{round(pct, 2):.2f}%"
