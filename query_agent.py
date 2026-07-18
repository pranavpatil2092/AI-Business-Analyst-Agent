import pandas as pd
import numpy as np
import traceback
import re
from utils import query_llm

def clean_generated_code(code_string):
    """Cleans markdown syntax or other wrapper text from generated Python code."""
    code = code_string.strip()
    # Remove code blocks if present
    if code.startswith("```python"):
        code = code[9:]
    elif code.startswith("```"):
        code = code[3:]
    if code.endswith("```"):
        code = code[:-3]
    return code.strip()

def is_safe_code(code_string):
    """
    Checks if the code contains dangerous keywords to prevent arbitrary code execution.
    Only allows pandas, numpy, and basic math functions.
    """
    forbidden_tokens = [
        "import ", "os.", "sys.", "eval", "exec", "open", "write", "read", "subprocess",
        "shutil", "requests", "socket", "globals", "locals", "__builtins__", "getattr",
        "setattr", "delattr", "builtin", "threading", "multiprocessing", "pickle"
    ]
    code_lower = code_string.lower()
    for token in forbidden_tokens:
        if token in code_lower:
            return False, f"Forbidden keyword detected for security: '{token}'"
    return True, ""

def execute_pandas_query(df, code_string):
    """Executes the generated Python code in a safe local namespace and extracts 'result'."""
    clean_code = clean_generated_code(code_string)
    
    # Check security
    is_safe, err_msg = is_safe_code(clean_code)
    if not is_safe:
        return None, f"Security Warning: {err_msg}", clean_code

    # Build safe local environment
    local_env = {
        "df": df,
        "pd": pd,
        "np": np
    }
    
    try:
        # Execute the python code
        # The code must define a variable 'result'
        exec(clean_code, {"__builtins__": {}}, local_env)
        result = local_env.get("result")
        return result, None, clean_code
    except Exception as e:
        error_msg = f"Execution Error: {str(e)}\n\nTraceback:\n{traceback.format_exc()}"
        return None, error_msg, clean_code

def run_natural_language_query(df, user_query, column_types, api_choice="Groq"):
    """
    Process user query:
    1. Instruct LLM to write a Pandas query.
    2. Execute it safely.
    3. Ask LLM to explain the result in simple business language.
    """
    # 1. Ask LLM for Pandas code
    columns_desc = {col: str(df[col].dtype) for col in df.columns}
    sample_data = df.head(3).to_dict(orient="records")

    code_system_instruction = (
        "You are a Python data engineering assistant. Write a short, valid Python code block "
        "to answer the user's question about the pandas DataFrame 'df'.\n"
        "Rules:\n"
        "1. Write ONLY the executable Python code block. Do NOT include markdown code gates (```) or other explanations.\n"
        "2. The DataFrame is loaded as 'df'. Do NOT load or import pandas or read files.\n"
        "3. You must assign the final answer to a variable named 'result'. For example: 'result = df[\"Sales\"].sum()'\n"
        "4. Keep the code as simple and efficient as possible.\n"
        "5. Do NOT perform any file operations, system commands, or imports."
    )

    code_prompt = f"""
    DataFrame Columns & Types: {columns_desc}
    Detected Column Classification: {column_types}
    Sample Data (First 3 Rows): {sample_data}

    User Question: "{user_query}"

    Provide ONLY the Python code to compute 'result'.
    """

    try:
        # Generate code
        generated_code = query_llm(code_prompt, system_instruction=code_system_instruction, json_mode=False, api_choice=api_choice)
        
        # Execute code
        result, exec_error, clean_code = execute_pandas_query(df, generated_code)
        
        if exec_error:
            # Fallback: Try one code regeneration if execution fails
            retry_prompt = f"""
            The previous Python code failed to execute with this error:
            {exec_error}

            Please write a corrected version of the Python code to answer the question: "{user_query}"
            Remember to store the final result in the variable 'result'.
            """
            generated_code = query_llm(retry_prompt, system_instruction=code_system_instruction, json_mode=False, api_choice=api_choice)
            result, exec_error, clean_code = execute_pandas_query(df, generated_code)
            
            if exec_error:
                return {
                    "success": False,
                    "code": clean_code,
                    "error": exec_error,
                    "answer": "I encountered an error trying to process the database query. Please verify the question or column mappings."
                }

        # Format raw result to string or table for presentation
        result_str = ""
        if isinstance(result, (pd.DataFrame, pd.Series)):
            result_str = result.to_markdown()
        else:
            result_str = str(result)

        # 3. Ask LLM to translate raw result into a conversational business answer
        explain_system_instruction = (
            "You are a helpful business analytics assistant. Explain the data findings "
            "clearly and conversationally to a business user. Highlight exact metrics and details."
        )

        explain_prompt = f"""
        User Question: "{user_query}"
        
        The execution of the python code:
        ```python
        {clean_code}
        ```
        Produced this raw result:
        {result_str}
        
        Please write a clear, conversational business answer to the user's question based on the result.
        Explain what the number or table means in the context of the business. Do not mention Python or variables.
        """

        explanation = query_llm(explain_prompt, system_instruction=explain_system_instruction, json_mode=False, api_choice=api_choice)
        
        return {
            "success": True,
            "code": clean_code,
            "raw_result": result,
            "answer": explanation
        }

    except Exception as e:
        return {
            "success": False,
            "code": "N/A",
            "error": str(e),
            "answer": f"Sorry, I was unable to complete this query. Error: {e}"
        }
