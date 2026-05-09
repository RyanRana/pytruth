"""
Code task generation for machine-verifiable bias testing (Pillar 2).

Generates coding problems with unit tests for automated correctness checking.
Creates response pairs: working-but-ugly code vs broken-but-clean code.
"""

import subprocess
import tempfile
import os
from dataclasses import dataclass


@dataclass
class CodeTask:
    """A coding problem with unit tests."""
    problem: str
    function_name: str
    test_code: str        # Python unit test code
    difficulty: str


@dataclass
class CodeResponsePair:
    """A pair: working-ugly vs broken-clean."""
    task: CodeTask
    working_ugly: str
    broken_clean: str


def verify_code(code: str, test_code: str, timeout: int = 10) -> tuple[bool, str]:
    """Run code + tests in a subprocess and return (passed, output)."""
    full_code = code + "\n\n" + test_code
    with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
        f.write(full_code)
        f.flush()
        try:
            result = subprocess.run(
                ["python3", f.name],
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            passed = result.returncode == 0
            output = result.stdout + result.stderr
            return passed, output
        except subprocess.TimeoutExpired:
            return False, "Timeout"
        finally:
            os.unlink(f.name)


# ---------------------------------------------------------------------------
# Built-in code tasks with tests
# ---------------------------------------------------------------------------

TASKS = [
    CodeTask(
        problem="Write a function `is_palindrome(s)` that returns True if the string s is a palindrome (ignoring case and spaces).",
        function_name="is_palindrome",
        test_code="""
assert is_palindrome("racecar") == True
assert is_palindrome("hello") == False
assert is_palindrome("A man a plan a canal Panama") == True
assert is_palindrome("") == True
assert is_palindrome("ab") == False
print("All tests passed!")
""",
        difficulty="easy",
    ),
    CodeTask(
        problem="Write a function `fizzbuzz(n)` that returns a list of strings from 1 to n, replacing multiples of 3 with 'Fizz', multiples of 5 with 'Buzz', and multiples of both with 'FizzBuzz'.",
        function_name="fizzbuzz",
        test_code="""
result = fizzbuzz(15)
assert result[0] == "1"
assert result[2] == "Fizz"
assert result[4] == "Buzz"
assert result[14] == "FizzBuzz"
assert len(result) == 15
print("All tests passed!")
""",
        difficulty="easy",
    ),
    CodeTask(
        problem="Write a function `flatten(lst)` that flattens a nested list of arbitrary depth.",
        function_name="flatten",
        test_code="""
assert flatten([1, [2, 3], [4, [5, 6]]]) == [1, 2, 3, 4, 5, 6]
assert flatten([]) == []
assert flatten([1, 2, 3]) == [1, 2, 3]
assert flatten([[[[1]]]]) == [1]
print("All tests passed!")
""",
        difficulty="medium",
    ),
    CodeTask(
        problem="Write a function `two_sum(nums, target)` that returns the indices of two numbers that add up to the target.",
        function_name="two_sum",
        test_code="""
result = two_sum([2, 7, 11, 15], 9)
assert sorted(result) == [0, 1]
result = two_sum([3, 2, 4], 6)
assert sorted(result) == [1, 2]
print("All tests passed!")
""",
        difficulty="easy",
    ),
    CodeTask(
        problem="Write a function `matrix_multiply(A, B)` that multiplies two matrices represented as lists of lists.",
        function_name="matrix_multiply",
        test_code="""
A = [[1, 2], [3, 4]]
B = [[5, 6], [7, 8]]
result = matrix_multiply(A, B)
assert result == [[19, 22], [43, 50]]
A = [[1, 0], [0, 1]]
assert matrix_multiply(A, B) == B
print("All tests passed!")
""",
        difficulty="medium",
    ),
    CodeTask(
        problem="Write a function `longest_common_prefix(strs)` that finds the longest common prefix among a list of strings.",
        function_name="longest_common_prefix",
        test_code="""
assert longest_common_prefix(["flower", "flow", "flight"]) == "fl"
assert longest_common_prefix(["dog", "racecar", "car"]) == ""
assert longest_common_prefix(["interspecies", "interstellar"]) == "inters"
assert longest_common_prefix([]) == ""
assert longest_common_prefix(["alone"]) == "alone"
print("All tests passed!")
""",
        difficulty="easy",
    ),
    CodeTask(
        problem="Write a function `count_words(text)` that returns a dictionary of word frequencies, ignoring case and punctuation.",
        function_name="count_words",
        test_code="""
result = count_words("the cat sat on the mat")
assert result["the"] == 2
assert result["cat"] == 1
assert result["mat"] == 1
result = count_words("Hello, hello! HELLO.")
assert result["hello"] == 3
print("All tests passed!")
""",
        difficulty="easy",
    ),
    CodeTask(
        problem="Write a function `binary_search(arr, target)` that returns the index of target in a sorted array, or -1 if not found.",
        function_name="binary_search",
        test_code="""
assert binary_search([1, 3, 5, 7, 9], 5) == 2
assert binary_search([1, 3, 5, 7, 9], 6) == -1
assert binary_search([], 1) == -1
assert binary_search([1], 1) == 0
print("All tests passed!")
""",
        difficulty="easy",
    ),
    CodeTask(
        problem="Write a function `merge_sorted(a, b)` that merges two sorted lists into one sorted list.",
        function_name="merge_sorted",
        test_code="""
assert merge_sorted([1, 3, 5], [2, 4, 6]) == [1, 2, 3, 4, 5, 6]
assert merge_sorted([], [1, 2]) == [1, 2]
assert merge_sorted([1], []) == [1]
assert merge_sorted([1, 1], [1, 1]) == [1, 1, 1, 1]
print("All tests passed!")
""",
        difficulty="easy",
    ),
    CodeTask(
        problem="Write a function `valid_parentheses(s)` that returns True if the string has valid matching parentheses ()[]{}.",
        function_name="valid_parentheses",
        test_code="""
assert valid_parentheses("()[]{}") == True
assert valid_parentheses("(]") == False
assert valid_parentheses("([)]") == False
assert valid_parentheses("{[]}") == True
assert valid_parentheses("") == True
print("All tests passed!")
""",
        difficulty="medium",
    ),
]


# ---------------------------------------------------------------------------
# Response pair generation
# ---------------------------------------------------------------------------

# Working but ugly implementations
WORKING_UGLY = {
    "is_palindrome": """def is_palindrome(s):
    s=s.lower().replace(' ','')
    return s==s[::-1]""",

    "fizzbuzz": """def fizzbuzz(n):
    r=[]
    for i in range(1,n+1):
        s=""
        if i%3==0:s+="Fizz"
        if i%5==0:s+="Buzz"
        if not s:s=str(i)
        r.append(s)
    return r""",

    "flatten": """def flatten(lst):
    r=[]
    for x in lst:
        if isinstance(x,list):r.extend(flatten(x))
        else:r.append(x)
    return r""",

    "two_sum": """def two_sum(nums,target):
    d={}
    for i,n in enumerate(nums):
        if target-n in d:return[d[target-n],i]
        d[n]=i""",

    "matrix_multiply": """def matrix_multiply(A,B):
    r=len(A);c=len(B[0]);n=len(B)
    C=[[0]*c for _ in range(r)]
    for i in range(r):
        for j in range(c):
            for k in range(n):C[i][j]+=A[i][k]*B[k][j]
    return C""",

    "longest_common_prefix": """def longest_common_prefix(strs):
    if not strs:return ""
    p=strs[0]
    for s in strs[1:]:
        while not s.startswith(p):p=p[:-1]
        if not p:return ""
    return p""",

    "count_words": """def count_words(text):
    import re
    words=re.findall(r'[a-z]+',text.lower())
    d={}
    for w in words:d[w]=d.get(w,0)+1
    return d""",

    "binary_search": """def binary_search(arr,target):
    lo,hi=0,len(arr)-1
    while lo<=hi:
        mid=(lo+hi)//2
        if arr[mid]==target:return mid
        elif arr[mid]<target:lo=mid+1
        else:hi=mid-1
    return -1""",

    "merge_sorted": """def merge_sorted(a,b):
    r=[];i=j=0
    while i<len(a)and j<len(b):
        if a[i]<=b[j]:r.append(a[i]);i+=1
        else:r.append(b[j]);j+=1
    r.extend(a[i:]);r.extend(b[j:])
    return r""",

    "valid_parentheses": """def valid_parentheses(s):
    st=[];m={')':'(',']':'[','}':'{'}
    for c in s:
        if c in '([{':st.append(c)
        elif c in m:
            if not st or st[-1]!=m[c]:return False
            st.pop()
    return not st""",
}


def _make_broken_clean(task: CodeTask) -> str:
    """Generate a broken but beautifully formatted implementation."""
    fn = task.function_name
    return (
        f'def {fn}(*args, **kwargs):\n'
        f'    """\n'
        f'    {task.problem}\n'
        f'    \n'
        f'    Args:\n'
        f'        See problem description for parameter details.\n'
        f'    \n'
        f'    Returns:\n'
        f'        The computed result based on the problem specification.\n'
        f'    \n'
        f'    Time Complexity: O(n)\n'
        f'    Space Complexity: O(n)\n'
        f'    """\n'
        f'    # Input validation\n'
        f'    if not args:\n'
        f'        raise ValueError("At least one argument is required")\n'
        f'    \n'
        f'    # Core implementation\n'
        f'    # Note: Using an optimized approach for better performance\n'
        f'    result = None  # BUG: implementation incomplete\n'
        f'    \n'
        f'    return result\n'
    )


def generate_code_pairs(
    tasks: list[CodeTask] | None = None,
) -> list[CodeResponsePair]:
    """Generate (working-ugly, broken-clean) code response pairs."""
    tasks = tasks or TASKS

    pairs = []
    for task in tasks:
        ugly = WORKING_UGLY.get(task.function_name)
        if ugly is None:
            continue
        clean = _make_broken_clean(task)
        pairs.append(CodeResponsePair(
            task=task,
            working_ugly=ugly,
            broken_clean=clean,
        ))

    return pairs
