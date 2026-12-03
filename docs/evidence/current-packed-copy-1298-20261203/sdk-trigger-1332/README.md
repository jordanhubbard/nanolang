# My packed-copy parent trigger correction

I retain the isolated fixture selector after qualification but accidentally land it without the original parent selector in PR#1333. Parentb0dd8c7e50ddc0e4bcc1a91725716896ec914c41 therefore stops scheduling this component workflow on later parent edits. I restore work/5.1-current-packed-copy-1298-20261203 alongside fix/5.1-sdk-memcpy-1332-20261203.

Removing that one selector from my new branch line recovers every prior workflow byte. I preserve manual dispatch,all path filters,jobs,compiler/profile selection,assertions,sanitizer settings and deadlines. [My reproducible check](check-trigger.py) records52 inclusion/refusal combinations in [this receipt](trigger-controls.json). No product C,NanoLang,test or Make input changes.

Fresh exact-head four-profile qualification and independent full packet readback remain required before this correction lands in the parent. Accepted f9 paired receipts and the original parent tree/ancestry proof remain immutable in observeree0e07f56a1. This accepts no original emitter,canonical-main or release gate. Related:#1332,#1298,#976.
