# NanoLang Error Codes

NanoLang's type-checker emits structured error codes of the form `[ENNN]` (errors) or `[WNNN]` (warnings). Each code appears at the start of the error banner, e.g.:

```
-- [E001] TYPE MISMATCH --- myfile.nano
```

## Type Errors

| Code | Name | Description |
|------|------|-------------|
| E001 | TYPE MISMATCH | An expression has the wrong type for its context (e.g. passing `int` where `string` expected). |
| E002 | ARITY MISMATCH | A function call passes the wrong number of arguments. |
| E011 | IMMUTABLE ASSIGNMENT | An assignment targets a variable declared without `mut`. |

## Name Errors

| Code | Name | Description |
|------|------|-------------|
| E003 | UNDEFINED VARIABLE | Reference to a variable that is not in scope. The hint may include a "Did you mean?" suggestion. |
| E004 | UNDEFINED FUNCTION | Call to a function that is not defined or imported. The hint may include a "Did you mean?" suggestion. |
| E005 | UNDEFINED IDENTIFIER | An identifier used in a type position (e.g. `List<T>`) that cannot be resolved. |
| E009 | UNDEFINED SYMBOL | A qualified name (`module::symbol`) refers to an unknown symbol. |

## Module / Visibility Errors

| Code | Name | Description |
|------|------|-------------|
| E006 | PRIVATE ACCESS | Attempt to call a function that is private to another module. Use `pub fn` to export it. |
| E007 | WRONG MODULE | A qualified name was used with the wrong module prefix. |
| E008 | NOT IMPORTED | A function from another module was used without importing it first. |

## Flow Errors

| Code | Name | Description |
|------|------|-------------|
| E010 | EXPRESSION HAS NO EFFECT | A pure expression appears as a statement with no side effects and its result is discarded. |

## Warnings

| Code | Name | Description |
|------|------|-------------|
| W001 | UNUSED VARIABLE | A variable is declared but never read. Prefix the name with `_` to suppress. |

## Example Output

```
-- [E003] UNDEFINED VARIABLE --- src/main.nano
I cannot find a variable named `coutn`.

42|     println coutn
                ^^^^^
Hint: Did you mean `count`?
```

```
-- [E002] ARITY MISMATCH --- src/main.nano
Function `greet` expects 1 argument(s), but got 2.

17|     let r = (greet "Alice" "Bob")
                 ^^^^^
Hint: Add or remove arguments to match the function signature.
```
