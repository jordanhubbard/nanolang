# My Language Specification — 5.0 Draft

I am reconciling this specification with my implementation. My language rules,
project policy and tested backend behavior are distinct. The versioned
[execution contract](../tests/language-contract/README.md) currently covers
seven programs on C seed, Stage 2, VM and AOT; it is not full conformance.
`make test-language-claims` checks the typing and shadow boundaries described
below. Features without corresponding evidence remain subject to the audit in
[my roadmap](ROADMAP.md). My [canonical style](CANONICAL_STYLE.md) identifies
recommended source forms and accepted legacy syntax.

## Table of Contents

1. [Introduction](#1-introduction)
2. [Lexical Structure](#2-lexical-structure)
3. [Types](#3-types)
   - 3.1 [Built-in Types](#31-built-in-types)
   - 3.2 [Type Annotations](#32-type-annotations)
   - 3.3 [Type Checking](#33-type-checking)
   - 3.4 [Composite Types](#34-composite-types)
     - 3.4.1 [Structs](#341-structs)
     - 3.4.2 [Enums](#342-enums)
     - 3.4.3 [Union Types](#343-union-types)
     - 3.4.4 [Generic Types](#344-generic-types)
     - 3.4.5 [First-Class Function Types](#345-first-class-function-types)
     - 3.4.6 [HashMap](#346-hashmap)
4. [Expressions](#4-expressions)
5. [Statements](#5-statements)
6. [Functions](#6-functions)
7. [Shadow Tests](#7-shadow-tests)
8. [Semantics](#8-semantics)
9. [Compilation Model](#9-compilation-model)
10. [Example Programs](#10-example-programs)
11. [Design Rationale](#11-design-rationale)
12. [Future Extensions](#12-future-extensions)

## 1. Introduction

I am a minimal, statically-typed programming language. I prioritize clarity and am designed for machines to write and humans to read. My design rests on these principles:

- **Unambiguity**: I recommend canonical forms while retaining accepted legacy syntax.
- **Explicitness**: I do not use implicit conversions or hide my behavior.
- **Testability**: My project policy requires useful shadow tests; enforcement and execution have gaps described in Section 7.
- **Simplicity**: I maintain a minimal feature set with clear semantics.

## 2. Lexical Structure

### 2.1 Comments

```nano
# Single-line comment
/* Multi-line comment */
```

### 2.2 Identifiers

My identifiers must start with a letter or underscore. They can be followed by letters, digits, or underscores.

```
identifier = (letter | "_") { letter | digit | "_" }
```

Examples: `x`, `my_var`, `count2`, `_internal`

### 2.3 Keywords

These are my reserved keywords. You cannot use them as identifiers.

```
fn       let      mut      set      if       else
while    for      in       return   assert   shadow
extern   int      float    bool     string   void
true     false    print    and      or       not
array    struct   enum     union    match    par
```

### 2.4 Literals

**Integer Literals**: A sequence of digits. You may use a leading `-` for negative values.
```nano
42
-17
0
```

**Float Literals**: Digits separated by a decimal point.
```nano
3.14
-0.5
2.0
```

**String Literals**: UTF-8 text enclosed in double quotes.
```nano
"Hello, World!"
"nanolang"
""
```

**Boolean Literals**: 
```nano
true
false
```

### 2.5 Operators and Delimiters

```
(  )  {  }  ,  :  =  ->
+  -  *  /  %  ==  !=  <  <=  >  >=
and  or  not
```

I support both prefix notation (`(+ a b)`) and infix notation (`a + b`) for my operators. I describe this in detail in Section 4.3.

### 2.6 Whitespace

I use whitespace (spaces, tabs, newlines) to separate tokens. Beyond that, I do not find it significant.

## 3. Types

### 3.1 Built-in Types

| Type     | Description                    | Example Values    |
|----------|--------------------------------|-------------------|
| `int`    | 64-bit signed integer          | `42`, `-17`, `0`  |
| `float`  | 64-bit floating point          | `3.14`, `-0.5`    |
| `bool`   | Boolean value                  | `true`, `false`   |
| `string` | UTF-8 encoded text             | `"hello"`         |
| `void`   | Absence of value (return only) | N/A               |

### 3.2 Type Annotations

I require explicit function parameter and return types. Local bindings can
infer their type from an initializer; annotate empty, generic, foreign and
otherwise unclear values.

Outside match patterns, `_` is an ordinary readable identifier. A later
`let _` shadows the previous binding after its initializer has been evaluated.
Leaving a nested block restores the outer binding; `_` does not discard its
initializer or change ownership rules.

```nano
let x = 42
let name: string = "Alice"

fn add(a: int, b: int) -> int {
    return (+ a b)
}
```

### 3.3 Type Checking

I check types before generating code. The C seed, Stage 2 and bytecode frontend
reject the tested missing function annotations, immutable reassignment and
integer-valued `if` condition in `tests/test_language_claims.py`. These cases
do not establish that every type error is caught. Resource analysis, FFI
boundaries and backend correspondence retain separate roadmap requirements.

```nano
let x: int = 42
let y: string = "hello"
# let z: int = y        # ERROR: Type mismatch
# let w: int = (+ x y)  # ERROR: Cannot add int and string
```

### 3.4 Composite Types

#### 3.4.1 Structs

I use structs to group related data.

```nano
struct Point {
    x: int,
    y: int
}

let p: Point = Point { x: 10, y: 20 }
let x_coord: int = p.x
```

#### 3.4.2 Enums

I define enums as a fixed set of named constants. I treat these constants as integers.

```nano
enum Status {
    Pending = 0,
    Active = 1,
    Complete = 2
}

let s: int = Status.Active
```

#### 3.4.3 Union Types

My union types represent a value that can be one of several variants. These are tagged unions.

```nano
union Result {
    Ok { value: int },
    Error { code: int, message: string }
}

fn divide(a: int, b: int) -> Result {
    if (== b 0) {
        return Result.Error { code: 1, message: "Division by zero" }
    } else {
        return Result.Ok { value: (/ a b) }
    }
}
```

**Union Construction:**

```nano
# Empty variant
let status: Status = Status.Ok {}

# Variant with fields
let result: Result = Result.Error { code: 1, message: "Failed" }
```

**Pattern Matching:**

I use `match` to select a value or execute statements from a sequence of
patterns. I evaluate the scrutinee once, then test arms in lexical source
order. For each arm I test its pattern, bind its payload when that pattern
matches, and evaluate its optional guard exactly once. The first matching arm
whose guard is absent or `true` wins. I do not move a wildcard to the end or
give a later named arm priority over it.

```nano
fn describe_result(result: Result, intercept: bool) -> string {
    return match result {
        _ if intercept => "intercepted",
        Ok(r) if (> r.value 0) => "positive",
        Ok(r) => "zero",
        Error(e) => e.message
    }
}
```

A guard has the exact checked type `bool`. Its pattern binding is visible in
the guard and body, but not in sibling arms or after the match. A false guard
ends that arm's scope before I try the next arm.

A wildcard is an ordinary always-matching pattern at its written position. I
allow early and repeated guarded wildcards because their guards may be false.
An unguarded wildcard, or one guarded by the literal `true`, is unconditional;
every later arm is unreachable and is a checked error.

Every value and statement match is statically total. An unguarded named arm,
an or-pattern arm, or one guarded by the literal `true` covers its named union
variants. Other guards do not establish coverage. A reachable unconditional
wildcard covers the remaining cases. Integer-literal matches require such a
wildcard. If I cannot establish coverage for another pattern domain, I reject
the match instead of inventing a default result.

An accepted match cannot normally miss. Every runtime nevertheless retains a
terminal invariant backstop for malformed values or a compiler/runtime defect.
It reports a first-person match failure and stops; it does not return `void`,
manufacture a zero value or continue after the match.

This is my approved shared source rule. My compiler routes are being aligned
to it. Until a route implements a supported part of this rule, it must issue a
precise checked capability refusal rather than silently preserve an older
wildcard order, accept an incomplete match or erase a guard. The implementation
and all-route acceptance remain tracked in my [roadmap](ROADMAP.md).

#### 3.4.4 Generic Types

I use generic types to allow parameterization. I implement these using monomorphization. I specialize generic types at compile time for each concrete type you use.

**Built-in Generic: List<T>**

```nano
# Create typed lists
let numbers: List<int> = (List_int_new)
(List_int_push numbers 1)
(List_int_push numbers 2)
(List_int_push numbers 3)

let names: List<string> = (List_string_new)
(List_string_push names "Alice")
(List_string_push names "Bob")

# Lists with user-defined types
struct Point { x: int, y: int }
let points: List<Point> = (List_Point_new)
```

**Generic Instantiation:**

When you use a generic type like `List<int>`, I generate specialized functions for that type:
- `List_int_new()`
- `List_int_push(list, value)`
- `List_int_length(list)`
- `List_int_get(list, index)`

**Monomorphization:**

I generate a separate implementation for each concrete type you use with a generic.

```nano
let integers: List<int> = (List_int_new)     # I generate List_int functions
let strings: List<string> = (List_string_new) # I generate List_string functions
```

I generate specialized C code for each instantiation to avoid runtime overhead.

#### 3.4.5 First-Class Function Types

I treat functions as first-class values. You can pass them as parameters, return them from other functions, or assign them to variables.

**Function Type Syntax:**

```nano
fn(param_type1, param_type2) -> return_type
```

**Function Variables:**

```nano
fn double(x: int) -> int {
    return (* x 2)
}

shadow double {
    assert (== (double 5) 10)
}

# Assign function to variable
let f: fn(int) -> int = double

# Call through variable
let result: int = (f 7)  # result = 14
```

**Functions as Parameters:**

```nano
fn apply_twice(op: fn(int) -> int, x: int) -> int {
    return (op (op x))
}

shadow apply_twice {
    assert (== (apply_twice double 5) 20)
}
```

**Functions as Return Values:**

```nano
fn get_operation(choice: int) -> fn(int) -> int {
    if (== choice 0) {
        return double
    } else {
        return triple
    }
}

shadow get_operation {
    let op: fn(int) -> int = (get_operation 0)
    assert (== (op 5) 10)
}
```

My function types do not expose underlying C function pointers. I treat them as opaque values.

#### 3.4.6 HashMap

I provide a HashMap as a generic hash table. Like my List type, I use monomorphization to generate specialized implementations for each combination of key and value types.

**Supported Key Types:**
- `int`
- `string`

**Supported Value Types:**
- `int`
- `string`

**Declaration:**

```nano
let scores: HashMap<string, int> = (map_new)
let counts: HashMap<int, int> = (map_new)
```

**Operations:**

| Function | Description | Example |
|----------|-------------|---------|
| `map_new` | Create empty map | `(map_new)` |
| `map_put` | Insert/update key-value | `(map_put hm "alice" 10)` |
| `map_get` | Retrieve value by key | `(map_get hm "alice")` |
| `map_has` | Check if key exists | `(map_has hm "alice")` |
| `map_size` | Get number of entries | `(map_size hm)` |

**Example:**

```nano
fn count_words(text: string) -> HashMap<string, int> {
    let counts: HashMap<string, int> = (map_new)
    (map_put counts "hello" 1)
    (map_put counts "world" 2)
    return counts
}

shadow count_words {
    let hm: HashMap<string, int> = (count_words "test")
    assert (== (map_has hm "hello") true)
    assert (== (map_get hm "hello") 1)
}
```

**Implementation Notes:**

I support HashMap in both my interpreter and my compiled modes. In interpreter mode, I use a runtime implementation. In compiled mode, I generate specialized C code. I manage HashMap memory automatically using ARC.

**Performance:** My hash table operations are O(1) on average. I rehash automatically when the load factor exceeds 0.75.

## 4. Expressions

### 4.1 Literals

I evaluate literals to their corresponding values.

```nano
42          # int
3.14        # float
"hello"     # string
true        # bool
```

### 4.2 Variables

I evaluate identifiers to the value of the named variable.

```nano
let x: int = 42
let y: int = x  # y = 42
```

### 4.3 Operations (Prefix and Infix)

I support both prefix notation and infix notation for my binary operators.

My prefix notation uses parentheses.

```nano
(+ 2 3)              # 5
(* (+ 2 3) 4)        # 20
(== x 5)             # Comparison
(and (> x 0) (< x 10))  # Logical AND
```

My infix notation uses standard operator placement.

```nano
2 + 3                # 5
(2 + 3) * 4          # 20
x == 5               # Comparison
(x > 0) and (x < 10)  # Logical AND with explicit grouping
```

My infix operators are: `+`, `-`, `*`, `/`, `%`, `==`, `!=`, `<`, `<=`, `>`, `>=`, `and`, `or`.

**Precedence**: I assign equal precedence to all my infix operators. I evaluate them strictly from left to right. I do not use PEMDAS. You must use parentheses if you want to control grouping.

```nano
a * (b + c)          # I add before I multiply
a + b * c            # I evaluate this as (a + b) * c
```

My unary operators `not` and `-` work without parentheses.

```nano
not flag             # Logical negation
-x                   # Numeric negation
```

You can mix these notations. I recommend prefix operators for dense expressions
and explicit grouping when using infix operators.

I reject `==` and `!=` when either operand is a struct, a tagged union, or a
variant payload bound by `match`.
Compare individual fields to define which values your program considers
equal. Use `match` to select the union variant and access its payload.

### 4.4 Arithmetic Operations

| Operator | Description    | Type Signature     |
|----------|----------------|--------------------|
| `+`      | Addition       | `(int, int) -> int` or `(float, float) -> float` |
| `-`      | Subtraction    | `(int, int) -> int` or `(float, float) -> float` |
| `*`      | Multiplication | `(int, int) -> int` or `(float, float) -> float` |
| `/`      | Division       | `(int, int) -> int` or `(float, float) -> float` |
| `%`      | Modulo         | `(int, int) -> int` |

### 4.5 Comparison Operations

My comparison operations all return a `bool`.

| Operator | Description      | Type Signature     |
|----------|------------------|--------------------|
| `==`     | Equal            | `(T, T) -> bool`   |
| `!=`     | Not equal        | `(T, T) -> bool`   |
| `<`      | Less than        | `(int, int) -> bool` or `(float, float) -> bool` |
| `<=`     | Less or equal    | `(int, int) -> bool` or `(float, float) -> bool` |
| `>`      | Greater than     | `(int, int) -> bool` or `(float, float) -> bool` |
| `>=`     | Greater or equal | `(int, int) -> bool` or `(float, float) -> bool` |

### 4.6 Logical Operations

| Operator | Description  | Type Signature          |
|----------|--------------|-------------------------|
| `and`    | Logical AND  | `(bool, bool) -> bool`  |
| `or`     | Logical OR   | `(bool, bool) -> bool`  |
| `not`    | Logical NOT  | `(bool) -> bool`        |

### 4.7 Function Calls

I always use prefix notation for function calls.

```nano
(add 2 3)
(multiply (add 1 2) 4)
(is_prime 17)
(println "hello")
```

### 4.8 If Expressions

I treat `if` as an expression that returns a value.

```nano
let x: int = if (> a 0) {
    42
} else {
    -1
}
```

When used as an expression (assigned to a variable or returned), I require both branches and they must return the same type. When used as a statement, `else` is optional.

I support `else if` chaining for multiple conditions.

```nano
if x > 10 {
    (println "big")
} else if x > 5 {
    (println "medium")
} else {
    (println "small")
}
```

### 4.9 Evaluation Order

I evaluate expressions from left to right.

```nano
(+ (f x) (g y))  # I evaluate f(x) before g(y)
(f x) + (g y)    # I evaluate f(x) before g(y)
```

## 5. Statements

### 5.1 Variable Declaration

I use `let` to declare variables.

```nano
let x: int = 42
let mut counter: int = 0
```

I make variables immutable by default. You must use `mut` to declare a mutable variable.

### 5.2 Assignment

I only allow you to reassign mutable variables. I use `set` for this.

```nano
let mut x: int = 0
set x (+ x 1)
# let y: int = 0
# set y 1  # ERROR: y is not mutable
```

### 5.3 While Loop

```nano
while condition {
    # body
}
```

I require the condition to be a `bool` expression. I execute the loop while the condition is `true`.

```nano
let mut i: int = 0
while (< i 10) {
    (println (int_to_string i))
    set i (+ i 1)
}
```

### 5.4 For Loop

```nano
for identifier in expression {
    # body
}
```

I provide the `for` loop as a way to iterate over a range.

```nano
for i in (range 0 10) {
    (println (int_to_string i))
}

# This is equivalent to:
let mut i: int = 0
while (< i 10) {
    (println (int_to_string i))
    set i (+ i 1)
}
```

### 5.5 Return Statement

```nano
return expression
```

I use this to return a value from a function. I check that the expression type matches the return type I defined for the function.

In 5.0, `return` inside a match arm exits the enclosing function. It does not
yield an arm-local result. An expression arm yields its expression; a block
arm yields its final expression after its preceding statements. See
[match values](CANONICAL_STYLE.md#match-values-in-50) for the canonical form.
Complete backend, nonlocal-control-flow and ownership coverage remains open.

### 5.6 Expression Statement

I allow any expression to be used as a statement.

```nano
(println "hello")
(add 2 3)  # I discard the result
```

### 5.7 Par Block

A `par` block is a statement that groups independent sub-blocks and declares to the compiler that they have no data dependencies on each other.

```nano
par {
    { set a (compute_a) }
    { set b (compute_b) }
    { set c (compute_c) }
}
```

This is an **independence annotation**, not a concurrency primitive. I do not automatically run the blocks in parallel threads. I use this information to enable optimizations (such as parallel compilation of the sub-blocks) and to help readers understand that the work inside is intentionally independent.

## 6. Functions

### 6.1 Function Definition

```nano
fn name(param1: type1, param2: type2) -> return_type {
    # body
}
```

My function contract requires that every function:
1. Defines explicit parameter types.
2. Defines an explicit return type.
3. Returns a value if the return type is not `void`.
4. Includes a useful shadow test under project policy, subject to the current
   enforcement distinction in Section 7.

### 6.2 Parameters

I pass parameters by value. I make them immutable within the function.

```nano
fn increment(x: int) -> int {
    # set x (+ x 1)  # ERROR: Parameters are immutable
    return (+ x 1)
}
```

### 6.3 Return Type

I require a return type for every function.
- If the function is not `void`, every returning path must supply that type.
  This is a language requirement, not a claim of complete return-path analysis
  in every backend.
- If the function is `void`, you can use `return` without a value or omit it.

```nano
fn get_sign(x: int) -> int {
    if (> x 0) {
        return 1
    } else {
        if (< x 0) {
            return -1
        } else {
            return 0
        }
    }
}

fn greet() -> void {
    (println "Hello")
}
```

### 6.4 External Functions (FFI)

I allow you to declare external functions to call the C standard library.

```nano
extern fn function_name(param: type) -> return_type
```

These declarations have no body and cannot have a shadow attached directly.
Foreign calls require an `unsafe` boundary; declaring an extern does not prove
its implementation or ABI safe. Test wrappers and integration boundaries.

```nano
# Declare external C functions
extern fn sqrt(x: float) -> float
extern fn pow(x: float, y: float) -> float
extern fn isdigit(c: int) -> int
extern fn strlen(s: string) -> int

# Use them in my code
fn hypotenuse(a: float, b: float) -> float {
    unsafe {
        let a_sq: float = (pow a 2.0)
        let b_sq: float = (pow b 2.0)
        return (sqrt (+ a_sq b_sq))
    }
}

shadow hypotenuse {
    assert (== (hypotenuse 3.0 4.0) 5.0)
}
```

Keep unsafe regions narrow, validate inputs and audit the declared ABI. My VM
co-process path isolates foreign execution from the VM process; native calls
have a different boundary. Neither `unsafe` nor process separation proves a
foreign function correct.

My bytecode signature lowering retains the name of an opaque type while
choosing its runtime tag. I test local and imported handle round trips,
transitive wrappers, ordinary record returns alongside opaque returns, and
wrong-kind argument rejection. The datetime example executes its shadows and
standalone bytecode with this representation. This does not establish nominal
opaque safety: module-qualified opaque lookup still falls back to short names,
and the checker permits overly broad struct/integer arguments. Those remain
explicit 5.0 work, not a guarantee implied by the runtime tag.

## 7. Shadow Tests

### 7.1 Purpose

I use shadow tests to state executable expectations. My current paths differ:

| Path | Observed failing-shadow behavior |
| --- | --- |
| C seed | I run selected shadows during compilation and reject a failing assertion. |
| Self-hosted native driver | I typecheck root shadows and run a separate native test executable before publishing native output. A failed assertion, signal, or ten-second execution deadline rejects compilation. |
| Self-hosted `--target c` | I check types and emit production C without invoking a native compiler or executing shadows; I report that distinction. |
| `nano_virt` bytecode CLI | I typecheck root-file shadow bodies, compile them into a separate verified NanoISA module, execute it in NanoVM and reject failures before publishing output. |

`tests/test_language_claims.py` checks these observations.
`make test-bytecode-shadows` also checks shadow-local array inference, malformed
shadow statements, nested function factories, and `abs`/`min`/`max` through test
and product execution. Min/max preserve left-to-right, exactly-once evaluation.
My shared checker validates array-literal element kinds before applying let/set
annotations. These checks do not establish complete lexical or generic typing.
`make test-bytecode-shadows` checks bytecode test execution, failure handling
and output preservation. Its compiler parent enforces a 10-second deadline;
test output goes to stderr. The child process is not a security sandbox.
My VM retains a `.nano` import's directory when locating its shared library.
I test foreign calls from absolute and relative nested paths, both with a
local `.build` directory and with `NANO_BUILD_CACHE`, in shadows and standalone
bytecode. My bytecode compiler builds imported manifest-backed C libraries
before running shadows or publishing output, including transitive imports.
It rejects failed shared-source compilation, failed linking, and absent or
empty library outputs. My runtime loader reads the manifest's library name;
it does not build libraries or install dependencies. Imports without a build
manifest continue to depend on available host or prebuilt foreign symbols.
These checks do not make artifacts independent of their recorded import paths,
provide a build sandbox, or establish atomic/concurrent C-library cache updates.
Production bytecode retains the original entry and omits the test harness.
Shadow-only root files are accepted by this CLI. Imported shadows are not
automatically included; import policy and full interpreted foreign ABI support remain gaps.
My AOT translator consumes the emitted bytecode; it cannot recover omitted
shadows or certify that a producer ran them.

`make test-native-shadows` checks the self-hosted driver, including root/import
selection, shadow-only files, inferred locals, scope rejection, output
preservation, `NDEBUG` and foreign cancellation of a child alarm. Native test
output goes to stderr; production output omits the harness. The deadline does
not restrict filesystem, network, or foreign-code authority. Compilation and
test execution are separate failure boundaries.

### 7.2 Syntax

```nano
shadow function_name {
    # test body with assertions
}
```

Project policy requires a useful shadow for each added or changed non-extern
named function. Put it near the function. My compilers do not universally
reject missing shadows; see canonical style for warnings and exemptions.

### 7.3 Assertions

I use `assert` within shadow tests to verify my behavior.

```nano
fn add(a: int, b: int) -> int {
    return (+ a b)
}

shadow add {
    assert (== (add 2 3) 5)
    assert (== (add 0 0) 0)
    assert (== (add -5 3) -2)
}
```

### 7.4 Assertion Semantics

I evaluate the boolean expression given to `assert`.
- If it is `true`, I continue.
- If it is `false`, execution fails. A failing shadow executed by the C seed
  fails compilation; an assertion in a program body fails when that path runs.

### 7.5 Coverage Requirements

I expect shadow tests to cover normal cases, edge cases, and boundary conditions.

### 7.6 Execution Order

Do not rely on immediate execution after a function definition or on a shared
ordering across backends. Write independent shadows. Until execution is
consistent, run important assertions from an explicit test entry point too.

## 8. Semantics

### 8.1 Static Scoping

I use static scoping. I resolve variables when I compile your code.

```nano
let x: int = 1

fn f() -> int {
    return x  # This is the global x
}

fn g() -> int {
    let x: int = 2
    return (f)  # I return 1
}

shadow f {
    assert (== (f) 1)
}

shadow g {
    assert (== (g) 1)
}
```

### 8.2 Variable Shadowing

I allow inner scopes to shadow variables from outer scopes.

```nano
let x: int = 1
{
    let x: int = 2  # I shadow the outer x
    print x         # I print 2
}
print x            # I print 1
```

### 8.3 Type Equivalence

I consider types equivalent only if they share the same name. I do not use structural typing.

Records are nominal. Two record types with the same fields are still distinct,
and records with the same name declared in different modules are distinct too.
As of 5.2.0 I enforce this before I publish any output. A distinct record is
refused at a declared return (#1153), a direct or qualified call argument
(#1146) and an `array_set`/`array_push` receiver (#1179). A record field typed
with a named opaque handle likewise refuses a distinct opaque handle (#1197).
The diagnostic for a record return is `E001 TYPE MISMATCH`:

```text
I require the declared nominal record type at this return.
```

### 8.4 No Implicit Conversions

I require all type conversions to be explicit.

```nano
let x: int = 42
# let y: float = x  # ERROR: I do not convert implicitly
```

### 8.5 Short-Circuit Evaluation

I use short-circuit evaluation for `and` and `or`.

```nano
(and false (expensive_computation))  # I do not call expensive_computation
(or true (expensive_computation))    # I do not call expensive_computation
```

## 9. Compilation Model

### 9.1 Phases

1. **Lexing**: I turn your source text into tokens.
2. **Parsing**: I turn those tokens into an AST.
3. **Type Checking**: I check the implemented type and control-flow rules.
4. **Shadow Handling**: My C seed executes selected shadows; other paths have
   the gaps in Section 7.
5. **Lowering**: My native compiler paths emit C. My bytecode frontend emits
   NanoISA for execution by NanoVM or translation by `nvm2c` to standalone C.
6. **Execution**: I build and run the native output or execute the bytecode.

My [5.0 NanoISA architecture](NANOISA_ONLY.md) sets the target pipeline.
Existing C-native bootstrap paths are not evidence that self-hosted NanoISA
lowering or canonical artifact equality is finished.

### 9.2 Shadow Test Compilation

I parse shadow blocks separately from ordinary functions. The C-seed native
path runs selected shadows before C emission and does not emit those blocks
as ordinary functions. This is not a universal description of test execution
across backends; see Section 7 and its characterization test.

### 9.3 C Transpilation

I produce clean C code.

```nano
fn add(a: int, b: int) -> int {
    return (+ a b)
}
```

I turn that into:

```c
int64_t add(int64_t a, int64_t b) {
    return a + b;
}
```

### 9.4 Entry Point

I require you to define a `main` function.

```nano
fn main() -> int {
    return 0
}

shadow main {
    assert (== (main) 0)
}
```

### 9.5 Built-in Functions

I provide built-in functions through my runtime. The following is an overview,
not a versioned inventory or a claim of support on every backend.

**Core I/O:**
- `print`, `println`
- `assert`

**Math Operations:**
- `abs`, `min`, `max`, `sqrt`, `pow`, `floor`, `ceil`, `round`, `sin`, `cos`, `tan`

**String Operations:**
- `str_length`, `str_concat`, `str_substring`, `str_contains`, `str_equals`
- `char_at`, `string_from_char`, `is_digit`, `is_alpha`, `is_alnum`, `is_whitespace`, `is_upper`, `is_lower`
- `int_to_string`, `string_to_int`, `digit_value`, `char_to_lower`, `char_to_upper`

**Array Operations:**
- `at`, `array_length`, `array_new`, `array_set`

**List Operations:**
- `list_int_*` operations for dynamic lists.

**OS Operations:**
- Functions for files, directories, paths, and system commands.

**Iteration:**
- `range`

I have documented these in [STDLIB.md](STDLIB.md).

## 10. Example Programs

### 10.1 Fibonacci

```nano
fn fib(n: int) -> int {
    if (<= n 1) {
        return n
    } else {
        return (+ (fib (- n 1)) (fib (- n 2)))
    }
}

shadow fib {
    assert (== (fib 0) 0)
    assert (== (fib 1) 1)
    assert (== (fib 2) 1)
    assert (== (fib 5) 5)
    assert (== (fib 10) 55)
}

fn main() -> int {
    print (fib 10)
    return 0
}

shadow main {
    assert (== (main) 0)
}
```

### 10.2 Prime Number Checker

```nano
fn is_prime(n: int) -> bool {
    if (< n 2) {
        return false
    }
    let mut i: int = 2
    while (< i n) {
        if (== (% n i) 0) {
            return false
        }
        set i (+ i 1)
    }
    return true
}

shadow is_prime {
    assert (== (is_prime 1) false)
    assert (== (is_prime 2) true)
    assert (== (is_prime 3) true)
    assert (== (is_prime 4) false)
    assert (== (is_prime 17) true)
    assert (== (is_prime 100) false)
}

fn main() -> int {
    for n in (range 1 20) {
        if (is_prime n) {
            (println (int_to_string n))
        }
    }
    return 0
}

shadow main {
    assert (== (main) 0)
}
```

## 11. Design Rationale

### 11.1 Why Both Prefix and Infix Notation?

I support both notations to balance precision and familiarity. My prefix notation makes nesting explicit and removes ambiguity. This is helpful for machines. My infix notation is familiar to humans.

To avoid traditional precedence issues, I give all my infix operators equal precedence. I evaluate them from left to right. I require you to use parentheses if you want a different order.

I only use prefix notation for my function calls. This keeps them distinct from my operators.

### 11.2 Why Mandatory Shadow Tests?

I require tests because implementation claims need executable evidence. A
passing shadow checks its assertions; it does not prove correctness for all
inputs. My formal-model theorems have their own scope in `formal/README.md`.

### 11.3 Why Static Typing?

I use static typing to catch errors before your code ever runs. It makes my semantics clearer and helps machines generate correct code.

### 11.4 Why C Transpilation?

My native bootstrap uses C as a portable compilation substrate and already
builds Stage 1 and Stage 2 from my source. My 5.0 architecture moves product
lowering through NanoISA and a thicker runtime. Passing bootstrap smoke tests
does not establish canonical output equality or compiler correctness.

## 12. Future Extensions

I track implementation order, acceptance criteria and verified completion in
[ROADMAP.md](ROADMAP.md), not a second feature checklist here. A parser form,
C-seed implementation, VM operation and self-hosted implementation are distinct
deliverables. Support in one does not establish support in the others.

My 5.0 direction is a general-purpose language with NanoISA and NanoVM carrying
higher-level runtime behavior. [NANOISA_ONLY.md](NANOISA_ONLY.md) describes that
architecture and its bootstrap boundary. I retain the existing C substrate
where it serves that goal; I do not equate adding a backend switch with
finishing a runtime feature.

This draft still needs broader executable coverage of collections, effects,
evaluation order, resources, modules and foreign boundaries. The seven-program
execution contract and the typing/shadow characterization suite are evidence
for their named cases, not a certificate for the rest of this document.
