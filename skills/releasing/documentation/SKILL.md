---
name: releasing-documentation
description: Bring my release prose current when its documented behavior changes.
---

# My release documentation

I update README, CONTRIBUTING, the user guide and the roadmap when the release
changes their claims. I describe tested behavior, open limitations and actual
commands. I keep original historical evidence intact.

I removed the timestamp freshness gate and its acknowledgement mechanism under
#1360. A changed source path and an unchanged document timestamp do not establish
a product defect. I do not require a separate documentation review or receipt.
My surviving compiler/example acceptance still exercises the language examples.
