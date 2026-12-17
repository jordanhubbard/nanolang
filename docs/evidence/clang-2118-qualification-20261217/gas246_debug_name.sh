#!/bin/sh
# I reproduce the GCC 15.2 / GNU as 2.46 debug-name behaviour without NanoLang.
# Each case prints the compile-unit DW_AT_name of `cc -g -c case.S`.
set -eu
work=$(mktemp -d); trap 'rm -rf "$work"' EXIT; cd "$work"
printf '*' > pay.bin
printf '.macro emit path\n.incbin "\\path"\n.endm\n' > m.s
name() { cc -g -c "$1" -o "$1.o"; readelf --debug-dump=info "$1.o" | sed -n 's/.*DW_AT_name.*: //p' | head -1; }
printf '.text\n.globl f\nf: nop\nret\n' > plain.S
printf '.include "m.s"\n.text\nf: nop\n' > include-only.S
printf '.macro emit path\n.incbin "\\path"\n.endm\n.text\nf: nop\n.data\nemit "pay.bin"\n' > macro-local.S
printf '.include "m.s"\n.text\n.globl f\nf: nop\nret\n.data\nemit "pay.bin"\n' > include-macro-incbin.S
cc --version | head -1; as --version | head -1
for c in plain include-only macro-local include-macro-incbin; do echo "$c.S -> $(name $c.S)"; done
