"""Tools used by the AI agent: document search and safe calculator."""

import ast

from langchain_core.tools import tool

from retriever import retrieve_documents


def evaluate_math_node(node):
    """Safely evaluate one AST node for basic arithmetic (+, -, *, /, parentheses)."""
    if isinstance(node, ast.Expression):
        return evaluate_math_node(node.body)

    if isinstance(node, ast.Constant):
        # Reject booleans and text; only allow numbers
        if isinstance(node.value, bool):
            raise ValueError("Boolean values are not allowed.")
        if not isinstance(node.value, (int, float)):
            raise ValueError("Only numeric values are permitted in mathematical expressions.")
        return node.value

    if isinstance(node, ast.BinOp):
        # Evaluate the left and right sides of the math operation
        left_value = evaluate_math_node(node.left)
        right_value = evaluate_math_node(node.right)

        if isinstance(node.op, ast.Add):
            return left_value + right_value
        elif isinstance(node.op, ast.Sub):
            return left_value - right_value
        elif isinstance(node.op, ast.Mult):
            return left_value * right_value
        elif isinstance(node.op, ast.Div):
            return left_value / right_value
        else:
            raise ValueError(
                "Unsupported operator. Only +, -, *, /, and parentheses are allowed."
            )

    if isinstance(node, ast.UnaryOp):
        # Handle positive (+5) or negative (-5) numbers
        operand_value = evaluate_math_node(node.operand)

        if isinstance(node.op, ast.UAdd):
            return +operand_value
        elif isinstance(node.op, ast.USub):
            return -operand_value
        else:
            raise ValueError("Unsupported unary operator.")

    # Block variables, function calls, imports, and any other Python syntax
    raise ValueError("Unsupported syntax in mathematical expression.")


@tool
def search_financial_documents(question: str) -> str:
    """Search the provided debt and credit financial education PDF documents for relevant information.

    Use this tool when the user asks questions about debt, debt management, debt repayment,
    debt collectors, credit, credit reports, credit scores, disputing credit report errors,
    or other topics covered in the financial booklets.
    """
    if not question or question.strip() == "":
        return "No question was provided to search the financial documents."

    try:
        documents = retrieve_documents(question)
    except Exception as error:
        return f"Unable to retrieve financial documents: {error}"

    if len(documents) == 0:
        return "No relevant information was found in the provided financial documents."

    formatted_chunks = []
    for doc in documents:
        source = doc.metadata.get("source", "Unknown document")
        page = doc.metadata.get("page", "Unknown")
        content = doc.page_content.strip()

        if content != "":
            chunk_text = f"[Source: {source}, Page {page}]\n{content}"
            formatted_chunks.append(chunk_text)

    if len(formatted_chunks) == 0:
        return "No usable information was found in the retrieved financial document chunks."

    return "\n\n---\n\n".join(formatted_chunks)


@tool
def calculate(expression: str) -> str:
    """Perform a deterministic arithmetic calculation from a mathematical expression string.

    Supports addition (+), subtraction (-), multiplication (*), division (/), and parentheses.
    Example: "1500 / 5000 * 100" returns "30.0".
    """
    if not expression or expression.strip() == "":
        return "Error: Mathematical expression cannot be empty."

    cleaned_expression = expression.strip()

    try:
        # Parse the string into an AST tree so unsafe Python code cannot run
        parsed_tree = ast.parse(cleaned_expression, mode="eval")
        result = evaluate_math_node(parsed_tree)
        return str(result)
    except ZeroDivisionError:
        return "Error: Division by zero is not allowed."
    except (SyntaxError, ValueError, TypeError) as error:
        return f"Error: Invalid mathematical expression ({error})."
