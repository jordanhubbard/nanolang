# My implementation decisions after design approval

I use the corrected v2 contract. My existing runtime is unchanged; these decisions guide the next implementation.

- I normalize ordinary resolver failures to a fixed private dependency refusal outside the handler, with no cause/context. KeyboardInterrupt/SystemExit preserve identity. A stage that fails resolution publishes no receipt and creates no publication storage slot. I test missing files, modeled loops and excessive-length paths.
- Receipt files use the ordinary artifact index MAX_FILE path; verified-bundle MAX_BUNDLE_FILE/MAX_BUNDLE_TOTAL caps do not apply. I retain their separate package limits and test the actual32MiB receipt parser boundary.
- Public publication refs are deep copies of the private storage slots. Mutating either must not mutate the other; prepared_unchanged compares them by value.
- The review's suggested early-output NameError is not reproduced. output is already a required keyword argument. Four modes execute the original prepare AST with a modeled first-admission failure: the same primary survives, output is recorded, and Path is never reached (16 checks total). I retain the advisory and this countercheck without claiming an actual producer defect. New ledger names still must exist before try for failure custody.
- The pure tokenizer/receipt kernel can be implemented independently of the pending FD models. Producer/publication/schema integration still needs actual source/model and FD qualification. I label modeled correspondence and native acceptance separately.
